#!/usr/bin/env python3
"""metalrouter: negotiated-congestion (PathFinder) grid router on the Apple GPU (Metal).

usage: metalrouter.py -de board.dsn -do board.ses [--pitch 50] [--iters 60] [--report r.json]
"""
import argparse
import json
import math
import os
import struct
import sys
import time

import numpy as np
import Metal

import dsn as dsnmod
import grid as gridmod

HERE = os.path.dirname(os.path.abspath(__file__))
SIMD_PER_ROW = ('prep', 'sweep_h')
LEVELS = 4          # Steiner levels above the seed connection
JOB_DT = np.dtype([('x0', '<i4'), ('y0', '<i4'), ('w', '<i4'), ('h', '<i4'), ('net', '<i4'),
                   ('cls', '<i4'), ('src', '<i4'), ('dst', '<i4'), ('off', '<u4'),
                   ('poff', '<u4'), ('maxlen', '<i4'), ('plen', '<i4'), ('tlay', '<i4')])


class GPU:
    def __init__(self):
        self.dev = Metal.MTLCreateSystemDefaultDevice()
        src = open(os.path.join(HERE, 'kernels.metal')).read()
        opts = Metal.MTLCompileOptions.new()
        lib, err = self.dev.newLibraryWithSource_options_error_(src, opts, None)
        if lib is None:
            raise RuntimeError(str(err))
        self.pso = {}
        for name in ('prep', 'sweep_h', 'sweep_v', 'backtrace', 'clear_bits', 'stamp',
                     'conflicts'):
            fn = lib.newFunctionWithName_(name)
            pso, err = self.dev.newComputePipelineStateWithFunction_error_(fn, None)
            if pso is None:
                raise RuntimeError(f'{name}: {err}')
            self.pso[name] = pso
        self.q = self.dev.newCommandQueue()
        self.bufs = {}

    def buf(self, key, nbytes, dtype=np.uint8):
        """Shared (zero-copy) buffer with numpy view; reallocated only when growing."""
        count = int(nbytes) // np.dtype(dtype).itemsize
        nbytes = max(16, int(nbytes))
        b = self.bufs.get(key)
        if b is None or b[0].length() < nbytes:
            mb = self.dev.newBufferWithLength_options_(max(nbytes, int(nbytes * 1.25)),
                                                       Metal.MTLResourceStorageModeShared)
            self.bufs[key] = b = (mb, mb.contents().as_buffer(mb.length()))
        return b[0], np.frombuffer(b[1], dtype=dtype, count=count)

    def encode(self, cb, name, binds, n, n2=1):
        enc = cb.computeCommandEncoder()
        enc.setComputePipelineState_(self.pso[name])
        for idx, b in binds.items():
            if isinstance(b, (bytes, bytearray)):
                enc.setBytes_length_atIndex_(b, len(b), idx)
            else:
                enc.setBuffer_offset_atIndex_(b, 0, idx)
        tg = min(256, self.pso[name].maxTotalThreadsPerThreadgroup())
        if name in SIMD_PER_ROW:   # one 32-wide SIMD-group per row, n = rows
            enc.dispatchThreadgroups_threadsPerThreadgroup_(
                Metal.MTLSizeMake(max(1, (n + 7) // 8), 1, 1), Metal.MTLSizeMake(256, 1, 1))
        else:
            enc.dispatchThreads_threadsPerThreadgroup_(Metal.MTLSizeMake(max(1, n), n2, 1),
                                                       Metal.MTLSizeMake(tg, 1, 1))
        enc.endEncoding()

    def run(self, fn):
        cb = self.q.commandBuffer()
        fn(cb)
        cb.commit()
        cb.waitUntilCompleted()


def mst_edges(pts):
    n = len(pts)
    if n < 2:
        return []
    P = np.array(pts)
    inT = np.zeros(n, bool)
    inT[0] = True
    best = np.hypot(*(P - P[0]).T)
    par = np.zeros(n, int)
    edges = []
    for _ in range(n - 1):
        b = np.where(inT, np.inf, best)
        k = int(np.argmin(b))
        edges.append((par[k], k))
        inT[k] = True
        dk = np.hypot(*(P - P[k]).T)
        upd = dk < best
        best = np.where(upd, dk, best)
        par = np.where(upd, k, par)
    return edges


class Router:
    def __init__(self, d, pitch=50.0, log=print, steiner=False, plane_share=4000.0):
        self.d, self.log = d, log
        self.steiner = steiner
        self.plane_share = plane_share   # um; 0 = every plane pad gets its own via
        self.bpen = 1.0
        self.finish_iters, self.finish_stall = 40, 15
        t = time.time()
        self.g = g = gridmod.Grid(d, pitch)
        self.t_grid = time.time() - t
        self.gpu = GPU()
        self.W, self.H = g.W, g.H
        self.HW = g.W * g.H
        self.C = g.ncls
        self.L = g.L
        self.NW = (len(d.nets) + 32) // 32
        gpu = self.gpu
        self.b_padT, v = gpu.buf('padT', g.padT.nbytes, np.int16); v[:] = g.padT.ravel()
        self.b_padV, v = gpu.buf('padV', g.padV.nbytes, np.int16); v[:] = g.padV.ravel()
        self.b_padIn, v = gpu.buf('padIn', g.padIn.nbytes, np.int16); v[:] = g.padIn.ravel()
        self.b_maskT, self.maskT = gpu.buf('maskT', self.C * self.L * self.HW * self.NW * 4,
                                           np.uint32)
        self.b_maskV, self.maskV = gpu.buf('maskV', self.C * self.HW * self.NW * 4, np.uint32)
        self.maskT[:] = 0
        self.maskV[:] = 0
        self.b_hist, self.hist = gpu.buf('hist', self.L * self.HW * 4, np.float32)
        self.b_histV, self.histV = gpu.buf('histV', self.HW * 4, np.float32)
        self.hist[:] = 0
        self.histV[:] = 0
        # clearance thresholds (squared, in cells)
        C, cls, M = self.C, d.classes, 0.0   # cell-to-cell distances are exact multiples of the pitch
        thr = np.zeros((4, C, C), np.float32)
        for c in range(C):
            for o in range(C):
                cl = max(cls[c]['clearance'], cls[o]['clearance']) + M
                wc, wo = cls[c]['width'] / 2, cls[o]['width'] / 2
                vc, vo = cls[c]['via_r'], cls[o]['via_r']
                thr[0, c, o] = ((cl + wc + wo) / pitch) ** 2
                thr[1, c, o] = ((cl + wc + vo) / pitch) ** 2
                thr[2, c, o] = ((cl + vc + wo) / pitch) ** 2
                thr[3, c, o] = ((cl + vc + vo) / pitch) ** 2
        self.b_thr, v = gpu.buf('thr', thr.nbytes, np.float32); v[:] = thr.ravel()
        # terminal cells per pad (copper contains the cell and the pad's net may use it)
        npad = len(d.pads)
        lists = []
        nz = np.argwhere(g.padIn > 0)
        pv = g.padIn[nz[:, 0], nz[:, 1], nz[:, 2]]
        order = np.argsort(pv, kind='stable')
        nz, pv = nz[order], pv[order]
        bounds = np.searchsorted(pv, np.arange(1, npad + 2))
        for pi, p in enumerate(d.pads):
            c = nz[bounds[pi]:bounds[pi + 1]]
            if len(c) and p.net >= 0:
                lab = g.padT[d.net_class[p.net]][c[:, 0], c[:, 1], c[:, 2]]
                c = c[(lab == 0) | (lab == p.net + 1)]
            else:
                c = c[:0]
            lists.append((c[:, 0].astype(np.uint32) << 29) | (c[:, 1].astype(np.uint32) << 16)
                         | c[:, 2].astype(np.uint32))
        self.tlists = lists
        toff = np.r_[0, np.cumsum([len(x) for x in lists])].astype(np.uint32)
        tc = np.concatenate(lists).astype(np.uint32)
        self.tcount = np.diff(toff)
        self.b_tc, v = gpu.buf('tcells', tc.nbytes, np.uint32); v[:] = tc
        self.b_toff, v = gpu.buf('toff', toff.nbytes, np.uint32); v[:] = toff
        self._make_jobs()

    def _make_jobs(self):
        d, g = self.d, self.g
        jobs = []
        self.plane_conn = {}
        bynet = {}
        for pi, p in enumerate(d.pads):
            if p.net >= 0 and p.ref not in ('VIA', 'WIRE'):
                bynet.setdefault(p.net, []).append(pi)
        self.no_terminal = []
        for net, pis in sorted(bynet.items()):
            pla = g.plane_layer.get(net)
            if pla is not None:
                # plane net: every pad not already on the plane layer reaches it with a via.
                # Level 0 = pads spread at least plane_share um apart (own via); level 1 pads may
                # instead join a level-0 pad/track, a fixed via or a pad that is on the plane.
                conn = [self.tlists[pi] for pi in pis if d.layers[pla] in d.pads[pi].layers]
                for p in d.pads:
                    if p.ref == 'VIA' and p.net == net:
                        i, jy = g.to_cell(p.x, p.y)
                        conn.append(np.array([(l << 29) | (jy << 16) | i for l in range(g.L)],
                                             np.uint32))
                self.plane_conn[net] = np.concatenate(conn) if conn else np.zeros(0, np.uint32)
                lead = []
                for pi in sorted(pis, key=lambda q: (d.pads[q].y, d.pads[q].x)):
                    if self.tcount[pi] == 0:
                        self.no_terminal.append((d.pads[pi].ref, d.pads[pi].pin, d.nets[net]))
                        continue
                    if d.layers[pla] in d.pads[pi].layers:
                        continue
                    pp = (d.pads[pi].x, d.pads[pi].y)
                    # hierarchy: leaders >= 2.4 R apart, then >= 1.2 R apart, the rest join them
                    level = 0
                    if self.plane_share > 0:
                        for level, T in enumerate((2.4 * self.plane_share,
                                                   1.2 * self.plane_share, 0.0)):
                            if not any(math.dist(pp, (d.pads[q].x, d.pads[q].y)) < T
                                       for q, lq in lead if lq <= level):
                                break
                    lead.append((pi, level))
                    # the search region spans the nearest pad of a lower level (dst is used for
                    # the region only; the targets are the plane, that pad and its track)
                    up = [q for q, lq in lead if lq < level]
                    dst = min(up, key=lambda q: math.dist(pp, (d.pads[q].x, d.pads[q].y))) \
                        if up else pi
                    jobs.append(dict(net=net, cls=d.net_class[net], src=pi, dst=dst, margin=30,
                                     stuck=0, level=level, tlay=pla))
                continue
            # pads without a reachable terminal cell cannot be routed
            ok = []
            for pi in pis:
                if self.tcount[pi] > 0:
                    ok.append(pi)
                else:
                    self.no_terminal.append((d.pads[pi].ref, d.pads[pi].pin, d.nets[net]))
            pts = [(d.pads[pi].x, d.pads[pi].y) for pi in ok]
            edges = mst_edges(pts)

            def job(a, b, level):
                L = math.hypot(pts[a][0] - pts[b][0], pts[a][1] - pts[b][1]) / g.pitch
                m = int(min(60, max(16, 0.3 * L)))
                return dict(net=net, cls=d.net_class[net], src=ok[a], dst=ok[b], margin=m,
                            stuck=0, level=level, tlay=-1)
            if not self.steiner or len(ok) < 3:
                jobs += [job(a, b, 0) for a, b in edges]
                continue
            # Steiner-style: MST edges oriented towards a root near the centroid. A connection
            # (child -> parent pad) may also end on any own-net track routed at a lower level.
            P = np.array(pts)
            root = int(np.argmin(((P - P.mean(0)) ** 2).sum(1)))
            adj = {}
            for a, b in edges:
                adj.setdefault(a, []).append(b)
                adj.setdefault(b, []).append(a)
            depth, par, q = {root: 0}, {root: root}, [root]
            while q:
                a = q.pop(0)
                for b in adj.get(a, []):
                    if b not in depth:
                        depth[b], par[b] = depth[a] + 1, a
                        q.append(b)
            step = max(1, math.ceil(max(depth.values()) / (LEVELS + 1)))
            for b in range(len(ok)):
                if b != root:
                    jobs.append(job(b, par[b], (depth[b] - 1) // step))
        self.jobs = jobs
        self.net_jobs = {}
        for ji, j in enumerate(jobs):
            self.net_jobs.setdefault(j['net'], []).append(ji)
        self.margin0 = [j['margin'] for j in jobs]
        self.paths = [None] * len(jobs)     # np.uint32 path entries
        self.items = [None] * len(jobs)     # (items, meta)
        self.log(f'{len(jobs)} connections in {len(bynet)} nets, grid {g.W}x{g.H}x{g.L} '
                 f'({self.HW * g.L / 1e6:.2f} M cells), grid build {self.t_grid:.2f} s')
        if self.no_terminal:
            self.log(f'pads without a free terminal cell: {self.no_terminal}')

    def _region(self, j):
        d, g = self.d, self.g
        a, b = d.pads[j['src']], d.pads[j['dst']]
        bbs = [s.bbox() for s in a.shapes + b.shapes]
        x0, y0 = g.to_cell(min(bb[0] for bb in bbs), min(bb[1] for bb in bbs))
        x1, y1 = g.to_cell(max(bb[2] for bb in bbs), max(bb[3] for bb in bbs))
        m = j['margin']
        x0, y0 = max(0, x0 - m), max(0, y0 - m)
        x1, y1 = min(g.W - 1, x1 + m), min(g.H - 1, y1 + m)
        return x0, y0, x1 - x0 + 1, y1 - y0 + 1

    def _params(self, pres, viacost, dirpen, nitems=0):
        return struct.pack('<4i3fifi', self.W, self.H, self.NW, self.C, pres, viacost, dirpen,
                           nitems, self.bpen, self.L)

    def route_batch(self, act, pres, viacost, dirpen):
        """Shortest paths for the jobs in `act` against the current congestion masks."""
        gpu = self.gpu
        n = len(act)
        J = np.zeros(n, JOB_DT)
        off = poff = 0
        rows, cols = [], []
        tgt = []
        d = self.d
        for k, ji in enumerate(act):
            j = self.jobs[ji]
            cells = [self.tlists[j['dst']] if j['tlay'] < 0 else
                     self.plane_conn.get(j['net'], np.zeros(0, np.uint32))]
            if j['tlay'] >= 0 and j['level'] > 0:
                for jj in self.net_jobs[j['net']]:
                    o = self.jobs[jj]
                    if o['level'] < j['level'] and self.paths[jj] is not None:
                        cells += [self.paths[jj], self.tlists[o['src']]]
            elif self.steiner:
                for jj in self.net_jobs[j['net']]:
                    o = self.jobs[jj]
                    if o['level'] < j['level'] and self.paths[jj] is not None:
                        cells.append(self.paths[jj])
            tgt.append(np.concatenate(cells))
            x0, y0, w, h = self._region(j)
            ml = 6 * (w + h) + 64
            J[k] = (x0, y0, w, h, j['net'], j['cls'], j['src'], j['dst'], off, poff, ml, 0,
                    j['tlay'])
            rows.append(np.stack([np.full(h, k), np.arange(h)], 1))
            wp = (w + 31) // 32 * 32       # pad so SIMD-groups never straddle jobs
            cx = np.full(wp, -1)
            cx[:w] = np.arange(w)
            cols.append(np.stack([np.full(wp, k), cx], 1))
            off += w * h
            poff += ml
        b_jobs, vj = gpu.buf('jobs', J.nbytes, JOB_DT); vj[:] = J
        toff = np.r_[0, np.cumsum([len(x) for x in tgt])].astype(np.uint32)
        tc = np.concatenate(tgt).astype(np.uint32)
        b_jt, v = gpu.buf('jt', tc.nbytes, np.uint32); v[:] = tc
        b_jtoff, v = gpu.buf('jtoff', toff.nbytes, np.uint32); v[:] = toff
        rows = np.concatenate(rows).astype(np.int32)
        cols = np.concatenate(cols).astype(np.int32)
        b_rows, vr = gpu.buf('rows', rows.nbytes, np.int32); vr[:] = rows.ravel()
        b_cols, vc = gpu.buf('cols', cols.nbytes, np.int32); vc[:] = cols.ravel()
        b_cost, _ = gpu.buf('cost', off * (self.L + 1) * 4, np.float32)
        b_dist, _ = gpu.buf('dist', off * self.L * 4, np.float32)
        b_path, vpath = gpu.buf('path', poff * 4, np.uint32)
        b_ch, vch = gpu.buf('changed', n * 4, np.uint32)
        b_act, va = gpu.buf('active', n * 4, np.uint32); va[:] = np.arange(n)
        P = self._params(pres, viacost, dirpen)
        nr, nc = len(rows), len(cols)
        common = {0: b_jobs, 2: P, 10: b_cost, 11: b_dist}

        def prep(cb):
            gpu.encode(cb, 'prep', {**common, 1: b_rows, 3: self.b_padT, 4: self.b_padV,
                                    5: self.b_padIn, 6: self.b_maskT, 7: self.b_maskV,
                                    8: self.b_hist, 9: self.b_histV,
                                    12: struct.pack('<I', nr)}, nr)
        gpu.run(prep)
        rounds = 0
        while True:
            vch[:] = 0

            def sweeps(cb):
                for _ in range(2):
                    gpu.encode(cb, 'sweep_h', {**common, 1: b_rows, 13: b_ch,
                                               12: struct.pack('<I', nr)}, nr)
                    gpu.encode(cb, 'sweep_v', {**common, 1: b_cols, 13: b_ch,
                                               12: struct.pack('<I', nc)}, nc)
            gpu.run(sweeps)
            rounds += 2
            if not vch.any() or rounds > 400:
                break
        gpu.run(lambda cb: gpu.encode(cb, 'backtrace', {**common, 5: self.b_padIn, 14: b_path,
                                                        15: b_act, 21: b_jt,
                                                        22: b_jtoff,
                                                        12: struct.pack('<I', n)}, n))
        for k, ji in enumerate(act):
            pl = int(vj[k]['plen'])
            if pl == 0:
                self.paths[ji] = None
            else:
                o = int(vj[k]['poff'])
                self.paths[ji] = vpath[o:o + pl].copy()
        return rounds

    @staticmethod
    def _nvias(p):
        if p is None:
            return 0
        l = p >> 29
        return int((l[1:] != l[:-1]).sum())

    def _add_history(self, items, meta, bad, hfac):
        if not bad.any():
            return
        xs = (items[bad] & 0xffff).astype(np.int64)
        ys = (items[bad] >> 16).astype(np.int64)
        ls = ((meta[bad] >> 24) & 7).astype(np.int64)
        isv = ((meta[bad] >> 27) & 1).astype(bool)
        np.add.at(self.hist, ls[~isv] * self.HW + ys[~isv] * self.W + xs[~isv], hfac)
        np.add.at(self.histV, ys[isv] * self.W + xs[isv], hfac)

    def _select_reroute(self, items, meta, bad, per_job, failed, rng):
        """Partner nets at the conflicting cells; reroute only one side of each pair."""
        nj = len(self.jobs)
        partners = {}
        if bad.any():
            xs = (items[bad] & 0xffff).astype(np.int64)
            ys = (items[bad] >> 16).astype(np.int64)
            ls = ((meta[bad] >> 24) & 7).astype(np.int64)
            isv = ((meta[bad] >> 27) & 1).astype(bool)
            net = (meta[bad] & 0xffff).astype(np.int64)
            c = ((meta[bad] >> 16) & 0xff).astype(np.int64)
            gi = ys * self.W + xs
            base = np.where(isv, (c * self.HW + gi) * self.NW,
                            ((c * self.L + ls) * self.HW + gi) * self.NW)
            for k in range(self.NW):
                words = np.where(isv, self.maskV[np.where(isv, base + k, 0)],
                                 self.maskT[np.where(isv, 0, base + k)])
                for b in range(32):
                    on = (words >> np.uint32(b)) & 1
                    o = k * 32 + b
                    sel = (on == 1) & (net != o)
                    for n in np.unique(net[sel]):
                        partners.setdefault(int(n), set()).add(o)
        for ji in range(nj):
            j = self.jobs[ji]
            j['stuck'] = j['stuck'] + 1 if per_job[ji] > 0 else 0
            if j['stuck'] and j['stuck'] % 8 == 0:
                j['margin'] = min(int(j['margin'] * 1.5) + 8, 200)
        order = list(partners)
        rng.shuffle(order)
        self.last_partners = partners
        reroute, frozen = set(), set()
        for n in order:
            if n in frozen:
                continue
            reroute.add(n)
            frozen |= partners[n]
        reroute |= {self.jobs[ji]['net'] for ji in failed}
        return reroute

    def _repair(self, viacost, dirpen):
        """Drop conflicting connections greedily, then re-add unrouted ones one by one with
        every other net as a hard obstacle. Returns (dropped, readded)."""
        nj = len(self.jobs)
        dropped = []
        while True:
            _, _, _, per_job = self.conflicts()
            if per_job.max(initial=0) == 0:
                break
            ji = int(np.argmax(per_job))
            dropped.append(ji)
            self.paths[ji] = None
            self.items[ji] = self._items_of(ji)
            self._drop_orphans(self.jobs[ji]['net'])
            self.restamp({self.jobs[ji]['net']})
        # re-add unrouted connections one by one, other nets as hard obstacles
        readded = 0
        for _ in range(2):
            for ji in [k for k in range(nj) if self.paths[k] is None]:
                j = self.jobs[ji]
                j['margin'] = max(j['margin'], 100)
                self.route_batch([ji], 1e4, viacost, dirpen)
                if self.paths[ji] is None:
                    continue
                self.items[ji] = self._items_of(ji)
                self.restamp({j['net']})
                if self.conflicts()[3].max(initial=0) > 0:
                    self.paths[ji] = None
                    self.items[ji] = self._items_of(ji)
                    self.restamp({j['net']})
                else:
                    readded += 1
        return dropped, readded

    def _finish(self, routed, vc, dirpen, rng, hfac, iters=40, stall=15, pres0=50.0,
                pres_mul=1.3, pres_max=400.0):
        """Short PathFinder run that only touches conflicting / unrouted connections."""
        items, meta, flag, per_job = self.conflicts()
        failed = [ji for ji in routed if self.paths[ji] is None]
        bad = flag > 0
        act = [ji for ji in routed if self.jobs[ji]['net'] in
               self._select_reroute(items, meta, bad, per_job, failed, rng)]
        pres, best_bad, best_it = pres0, None, 0
        for it in range(iters):
            if not act:
                return
            self.route_levels(act, pres, vc, dirpen)
            for ji in act:
                self.items[ji] = self._items_of(ji)
            self.restamp({self.jobs[ji]['net'] for ji in act})
            items, meta, flag, per_job = self.conflicts()
            failed = [ji for ji in routed if self.paths[ji] is None]
            nbad = int((per_job > 0).sum()) + len(failed)
            if nbad == 0:
                return
            if best_bad is None or nbad < best_bad:
                best_bad, best_it = nbad, it
            if it - best_it >= stall:
                return
            bad = flag > 0
            self._add_history(items, meta, bad, hfac)
            act = [ji for ji in routed if self.jobs[ji]['net'] in
                   self._select_reroute(items, meta, bad, per_job, failed, rng)]
            pres = min(pres * pres_mul, pres_max)

    def renegotiate_vias(self, viacosts, dirpen, rng, hfac=0.3, iters=40, stall=12,
                         pres0=2.0, pres_mul=1.3, pres_max=200.0, base_vc=200.0, near=5):
        """Second PathFinder phase: connections with vias negotiate again with a higher via
        cost (other nets may move too). Keeps the conflict-free result with the fewest vias."""
        nj = len(self.jobs)
        routed = {ji for ji in range(nj) if self.paths[ji] is not None}
        best_v = sum(self._nvias(p) for p in self.paths)
        start_v = best_v
        best = list(self.paths)
        for vc in viacosts:
            self.hist *= 0.5
            self.histV *= 0.5
            act = [ji for ji in routed if self._nvias(self.paths[ji]) > 0]
            pres, last_good, cand = pres0, 0, None
            for it in range(iters):
                self.route_levels(act, pres, vc, dirpen)
                for ji in act:
                    self.items[ji] = self._items_of(ji)
                self.restamp({self.jobs[ji]['net'] for ji in act})
                items, meta, flag, per_job = self.conflicts()
                failed = [ji for ji in routed if self.paths[ji] is None]
                ncf = int((per_job > 0).sum())
                v = sum(self._nvias(p) for p in self.paths)
                if ncf <= near and not failed and (cand is None or (v + 4 * ncf) < cand[0]):
                    cand = (v + 4 * ncf, list(self.paths))
                if ncf == 0 and not failed:
                    last_good = it
                    if v < best_v:
                        best_v, best = v, list(self.paths)
                    act = [ji for ji in routed if self._nvias(self.paths[ji]) > 0]
                    rng.shuffle(act)
                    act = act[:max(1, len(act) // 3)]   # keep pushing a part of them
                elif it - last_good >= stall:
                    break
                else:
                    bad = flag > 0
                    self._add_history(items, meta, bad, hfac)
                    reroute = self._select_reroute(items, meta, bad, per_job, failed, rng)
                    act = [ji for ji in routed if self.jobs[ji]['net'] in reroute]
                pres = min(pres * pres_mul, pres_max)
            if cand is not None and cand[0] < best_v:
                # near-feasible: repair the few conflicts with the normal via cost
                self.paths = list(cand[1])
                for ji in range(nj):
                    self.items[ji] = self._items_of(ji)
                self.restamp(set(range(len(self.d.nets))))
                self._finish(routed, base_vc, dirpen, rng, hfac, iters=self.finish_iters,
                             stall=self.finish_stall)
                self._repair(base_vc, dirpen)
                v = sum(self._nvias(p) for p in self.paths)
                ok = all(self.paths[ji] is not None for ji in routed)
                self.log(f'  reneg repair: {v} vias, all routed {ok}')
                if ok and v < best_v:
                    best_v, best = v, list(self.paths)
            self.paths = list(best)
            for ji in range(nj):
                self.items[ji] = self._items_of(ji)
            self.restamp(set(range(len(self.d.nets))))
        self.log(f'via renegotiation: {start_v} -> {best_v} vias')

    def optimize_vias(self, costs, dirpen, rng, group=48, max_stretch=1.6):
        """Via removal: reroute connections that use vias with a high via cost, every other
        net a hard obstacle. Keep a new path only if it has fewer vias, is not much longer
        and conflicts with nothing; otherwise restore the old one."""
        def length(p):
            x = (p & 0xffff).astype(float)
            y = ((p >> 16) & 0x1fff).astype(float)
            return float(np.hypot(np.diff(x), np.diff(y)).sum()) + 1.0
        before = sum(self._nvias(p) for p in self.paths)
        for vc in costs:
            cand = [ji for ji, p in enumerate(self.paths) if self._nvias(p) > 0]
            rng.shuffle(cand)
            for g0 in range(0, len(cand), group):
                grp = cand[g0:g0 + group]
                old = {ji: self.paths[ji] for ji in grp}
                self.route_batch(grp, 1e4, vc, dirpen)
                for ji in grp:
                    p, o = self.paths[ji], old[ji]
                    if p is None or self._nvias(p) >= self._nvias(o) or \
                            length(p) > max_stretch * length(o) + 40:
                        self.paths[ji] = o
                    self.items[ji] = self._items_of(ji)
                nets = {self.jobs[ji]['net'] for ji in grp}
                self.restamp(nets)
                while True:     # two new paths in the same group may collide: undo them
                    per_job = self.conflicts()[3]
                    bad = [ji for ji in grp if per_job[ji] > 0 and self.paths[ji] is not old[ji]]
                    if not bad:
                        break
                    for ji in bad:
                        self.paths[ji] = old[ji]
                        self.items[ji] = self._items_of(ji)
                    self.restamp({self.jobs[ji]['net'] for ji in bad})
        after = sum(self._nvias(p) for p in self.paths)
        self.log(f'via optimisation: {before} -> {after} vias')

    def _drop_orphans(self, net):
        """Steiner: a connection that ended on a lower-level track of its net loses its
        connection when that track is dropped; drop it too (re-added later)."""
        g = self.g
        while True:
            changed = False
            for ji in self.net_jobs[net]:
                p = self.paths[ji]
                if p is None:
                    continue
                j = self.jobs[ji]
                e = int(p[0])
                l, x, y = e >> 29, e & 0xffff, (e >> 16) & 0x1fff
                lv = j['level']
                if j['tlay'] >= 0:
                    if l == j['tlay'] or np.any(self.plane_conn.get(net, np.zeros(0)) == p[0]):
                        continue
                    ok = any(self.paths[o] is not None and self.jobs[o]['level'] < lv and
                             (np.any(self.paths[o] == p[0]) or
                              int(g.padIn[l, y, x]) - 1 == self.jobs[o]['src'])
                             for o in self.net_jobs[net])
                else:
                    if int(g.padIn[l, y, x]) - 1 == j['dst']:
                        continue
                    ok = any(self.paths[o] is not None and self.jobs[o]['level'] < lv and
                             np.any(self.paths[o] == p[0]) for o in self.net_jobs[net])
                if not ok:
                    self.paths[ji] = None
                    self.items[ji] = self._items_of(ji)
                    changed = True
            if not changed:
                return

    def route_levels(self, act, pres, viacost, dirpen):
        rounds = 0
        for lv in sorted({self.jobs[ji]['level'] for ji in act}):
            sub = [ji for ji in act if self.jobs[ji]['level'] == lv]
            rounds += self.route_batch(sub, pres, viacost, dirpen)
        return rounds

    def reset(self):
        """Forget the routing (for another try with a different seed)."""
        self.maskT[:] = 0
        self.maskV[:] = 0
        self.hist[:] = 0
        self.histV[:] = 0
        for j, m in zip(self.jobs, self.margin0):
            j['margin'], j['stuck'] = m, 0
        self.paths = [None] * len(self.jobs)
        self.items = [None] * len(self.jobs)

    def _items_of(self, ji):
        p = self.paths[ji]
        j = self.jobs[ji]
        if p is None:
            return np.zeros(0, np.uint32), np.zeros(0, np.uint32)
        l = (p >> 29).astype(np.uint32)
        xy = p & 0x1fffffff
        base = np.uint32(j['net'] | (j['cls'] << 16))
        items = [xy]
        meta = [base | (l << 24)]
        sw = np.nonzero(l[1:] != l[:-1])[0]
        if len(sw):
            items.append(xy[sw])
            meta.append(np.full(len(sw), base | (1 << 27), np.uint32))
        return np.concatenate(items).astype(np.uint32), np.concatenate(meta).astype(np.uint32)

    def restamp(self, nets):
        """Remove the bits of `nets` and stamp their current paths."""
        gpu = self.gpu
        keep = np.full(self.NW, 0xffffffff, np.uint32)
        for n in nets:
            keep[n >> 5] &= ~np.uint32(1 << (n & 31))
        b_keep, vk = gpu.buf('keep', self.NW * 4, np.uint32); vk[:] = keep
        P = self._params(0, 0, 0)
        its, mts = [], []
        for ji, j in enumerate(self.jobs):
            if j['net'] in nets:
                it, mt = self.items[ji]
                its.append(it)
                mts.append(mt)
        it = np.concatenate(its) if its else np.zeros(0, np.uint32)
        mt = np.concatenate(mts) if mts else np.zeros(0, np.uint32)
        b_it, vi = gpu.buf('st_items', it.nbytes, np.uint32); vi[:] = it
        b_mt, vm = gpu.buf('st_meta', mt.nbytes, np.uint32); vm[:] = mt
        P2 = self._params(0, 0, 0, len(it))
        nT, nV = self.maskT.size, self.maskV.size

        def fn(cb):
            gpu.encode(cb, 'clear_bits', {6: self.b_maskT, 16: b_keep, 2: P,
                                          12: struct.pack('<I', nT)}, nT)
            gpu.encode(cb, 'clear_bits', {6: self.b_maskV, 16: b_keep, 2: P,
                                          12: struct.pack('<I', nV)}, nV)
            if len(it):
                gpu.encode(cb, 'stamp', {17: b_it, 18: b_mt, 2: P2, 6: self.b_maskT,
                                         7: self.b_maskV, 19: self.b_thr}, len(it), self.C)
        gpu.run(fn)

    def conflicts(self):
        gpu = self.gpu
        its = [self.items[ji][0] for ji in range(len(self.jobs))]
        mts = [self.items[ji][1] for ji in range(len(self.jobs))]
        lens = np.array([len(x) for x in its])
        it, mt = np.concatenate(its), np.concatenate(mts)
        b_it, vi = gpu.buf('cf_items', it.nbytes, np.uint32); vi[:] = it
        b_mt, vm = gpu.buf('cf_meta', mt.nbytes, np.uint32); vm[:] = mt
        b_f, vf = gpu.buf('cf_flag', it.nbytes, np.uint32)
        P = self._params(0, 0, 0, len(it))
        gpu.run(lambda cb: gpu.encode(cb, 'conflicts', {17: b_it, 18: b_mt, 2: P,
                                                        6: self.b_maskT, 7: self.b_maskV,
                                                        20: b_f}, len(it)))
        f = vf.copy()
        job_of = np.repeat(np.arange(len(self.jobs)), lens)
        per_job = np.bincount(job_of[f > 0], minlength=len(self.jobs))
        return it, mt, f, per_job

    def route(self, iters=60, viacost=20.0, dirpen=0.0, pres0=0.5, pres_mul=1.3, hfac=0.3,
              tmax=300, pres_max=200.0, seed=1, stall=25, via_passes=(600, 1500, 3000),
              renegotiate=True, reneg_costs=None):
        rng = np.random.default_rng(seed)
        t0 = time.time()
        nj = len(self.jobs)
        for ji in range(nj):
            self.items[ji] = self._items_of(ji)
        act = list(range(nj))
        pres = pres0
        hist_it = []
        best = None
        for it in range(iters):
            ta = time.time()
            rounds = self.route_levels(act, pres, viacost, dirpen)
            nets = {self.jobs[ji]['net'] for ji in act}
            for ji in act:
                self.items[ji] = self._items_of(ji)
            self.restamp(nets)
            items, meta, flag, per_job = self.conflicts()
            failed = [ji for ji in range(nj) if self.paths[ji] is None]
            for ji in failed:
                self.jobs[ji]['margin'] = min(self.jobs[ji]['margin'] * 2, 400)
            bad = flag > 0
            self._add_history(items, meta, bad, hfac)
            ncf = int((per_job > 0).sum())
            hist_it.append(dict(iter=it, active=len(act), rounds=rounds, conflict_jobs=ncf,
                                failed=len(failed), conflict_cells=int(bad.sum()),
                                t=round(time.time() - ta, 3)))
            self.log(f'iter {it:3d}: rerouted {len(act):4d}  sweeps {rounds:3d}  '
                     f'conflicting {ncf:4d}  failed {len(failed):3d}  '
                     f'{time.time() - ta:.3f} s')
            score = ncf + len(failed)
            if best is None or score < best[0]:
                best = (score, [p.copy() if p is not None else None for p in self.paths])
                best_it = it
            if ncf == 0 and not failed:
                break
            if time.time() - t0 > tmax or it - best_it >= stall:
                break
            reroute = self._select_reroute(items, meta, bad, per_job, failed, rng)
            act = [ji for ji in range(nj) if self.jobs[ji]['net'] in reroute]
            pres = min(pres * pres_mul, pres_max)
        # restore best and drop remaining conflicts greedily
        self.paths = best[1]
        for ji in range(nj):
            self.items[ji] = self._items_of(ji)
        self.restamp(set(range(len(self.d.nets))))
        dropped, readded = self._repair(viacost, dirpen)
        self.log(f'cleanup: re-added {readded} connections')
        if renegotiate:
            self.renegotiate_vias(reneg_costs or [viacost * 2.5, viacost * 1.6], dirpen, rng, pres0=30.0, stall=20, iters=60,
                                  base_vc=viacost)
        if via_passes:
            self.optimize_vias(via_passes, dirpen, rng)
        # A connection may end on a lower-level track of its net (shared plane vias, Steiner). If a later
        # pass rerouted that track, the end now hangs in the air: drop such connections and re-add them.
        for _ in range(3):
            before = sum(p is None for p in self.paths)
            for net in {j['net'] for j in self.jobs}:
                self._drop_orphans(net)
            if sum(p is None for p in self.paths) == before:
                break
            self.restamp(set(range(len(self.d.nets))))
            _, readded = self._repair(viacost, dirpen)
            self.log(f'orphan check: re-added {readded} connections')
        self.t_route = time.time() - t0
        self.iter_log = hist_it
        unrouted = [ji for ji in range(nj) if self.paths[ji] is None]
        self.log(f'routing {self.t_route:.2f} s, {len(unrouted)} unrouted '
                 f'({len(dropped)} dropped for conflicts)')
        return unrouted

    # ---------- output ----------
    def geometry(self):
        d, g = self.d, self.g
        routes = {}
        nvias = 0
        for ji, p in enumerate(self.paths):
            if p is None:
                continue
            j = self.jobs[ji]
            cl = d.classes[j['cls']]
            l = (p >> 29).astype(int)
            x = (p & 0xffff).astype(int)
            y = ((p >> 16) & 0x1fff).astype(int)
            wires, vias = routes.setdefault(j['net'], ([], []))
            # split into layer runs; path goes from dst terminal to src terminal
            starts = np.r_[0, np.nonzero(l[1:] != l[:-1])[0] + 1]
            ends = np.r_[starts[1:], len(p)]
            for k, (s, e) in enumerate(zip(starts, ends)):
                pts = [g.cell_xy(x[i], y[i]) for i in range(s, e)]
                if k == 0:
                    pi = int(g.padIn[l[0], y[0], x[0]]) - 1
                    if pi >= 0 and d.pads[pi].net == j['net']:
                        pts.insert(0, (d.pads[pi].x, d.pads[pi].y))
                if k == len(starts) - 1:
                    pts.append((d.pads[j['src']].x, d.pads[j['src']].y))
                if k > 0:
                    vx, vy = g.cell_xy(x[s], y[s])
                    vias.append((cl['via'], vx, vy))
                    nvias += 1
                pts = simplify(pts)
                if len(pts) >= 2:
                    wires.append((d.layers[l[s]], cl['width'], pts))
        self.nvias = nvias
        return routes


def simplify(pts):
    out = [pts[0]]
    for p in pts[1:]:
        if abs(p[0] - out[-1][0]) < 1e-6 and abs(p[1] - out[-1][1]) < 1e-6:
            continue
        if len(out) >= 2:
            a, b = out[-2], out[-1]
            cr = (b[0] - a[0]) * (p[1] - b[1]) - (b[1] - a[1]) * (p[0] - b[0])
            dot = (b[0] - a[0]) * (p[0] - b[0]) + (b[1] - a[1]) * (p[1] - b[1])
            if abs(cr) < 1e-3 and dot > 0:
                out[-1] = p
                continue
        out.append(p)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('-de', required=True)
    ap.add_argument('-do', required=True)
    ap.add_argument('--pitch', type=float, default=50.0)
    ap.add_argument('--iters', type=int, default=80)
    ap.add_argument('--via-cost', type=float, default=200.0)
    ap.add_argument('--dir-penalty', type=float, default=0.0)
    ap.add_argument('--edge-clearance', type=float, default=200.0, help='um')
    ap.add_argument('--max-time', type=float, default=300)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--plane-share', type=float, default=4000.0,
                    help='um: plane-net pads closer than this may share a via (0 = one via per pad)')
    ap.add_argument('--tries', type=int, default=1,
                    help='route N times with seeds seed..seed+N-1 and keep the best result')
    ap.add_argument('--bottom-cost', type=float, default=1.0,
                    help='cost factor of tracks on the second layer (>1 keeps tracks on top)')
    ap.add_argument('--no-via-opt', action='store_true', help='skip the via-removal passes')
    ap.add_argument('--no-reneg', action='store_true', help='skip via renegotiation (quick estimate runs)')
    ap.add_argument('--steiner', action='store_true',
                    help='experimental: join multi-pin nets to their own routed tree')
    ap.add_argument('--report')
    a = ap.parse_args()
    t0 = time.time()
    d = dsnmod.load(a.de)
    d.edge_clearance = a.edge_clearance
    r = Router(d, a.pitch, steiner=a.steiner, plane_share=a.plane_share)
    r.bpen = a.bottom_cost
    best = None
    for t in range(a.tries):
        if t:
            r.reset()
        un = r.route(iters=a.iters, viacost=a.via_cost, dirpen=a.dir_penalty, tmax=a.max_time,
                     seed=a.seed + t, via_passes=() if a.no_via_opt else (600, 1500, 3000),
                     renegotiate=not a.no_reneg)
        key = (len(un), sum(Router._nvias(p) for p in r.paths))
        if a.tries > 1:
            print(f'try {t + 1}/{a.tries} (seed {a.seed + t}): {len(r.jobs) - key[0]}/{len(r.jobs)} '
                  f'connections, {key[1]} vias, {r.t_route:.1f} s')
        if best is None or key < best[0]:
            best = (key, list(r.paths), un, r.iter_log, r.t_route)
    _, r.paths, unrouted, r.iter_log, r.t_route = best
    routes = r.geometry()
    name = os.path.splitext(os.path.basename(a.de))[0]
    dsnmod.write_ses(a.do, d, routes, name)
    total = time.time() - t0
    print(f'total {total:.2f} s, {len(r.jobs) - len(unrouted)}/{len(r.jobs)} connections, '
          f'{r.nvias} vias -> {a.do}')
    if a.report:
        json.dump(dict(total_s=total, grid_s=r.t_grid, route_s=r.t_route,
                       connections=len(r.jobs), unrouted=len(unrouted), vias=r.nvias,
                       unrouted_list=[(d.nets[r.jobs[ji]['net']],
                                       d.pads[r.jobs[ji]['src']].ref + '-' +
                                       d.pads[r.jobs[ji]['src']].pin,
                                       d.pads[r.jobs[ji]['dst']].ref + '-' +
                                       d.pads[r.jobs[ji]['dst']].pin) for ji in unrouted],
                       iterations=r.iter_log), open(a.report, 'w'), indent=1)


if __name__ == '__main__':
    main()
