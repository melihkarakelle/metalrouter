"""Rasterize a DSN design into the GPU router's grids.

Grids (H x W, cell centres at x0 + (i+0.5)*pitch):
  padT[c][l]  int16  trace access for net class c on layer l: 0 free, n+1 only net n, -1 blocked
  padV[c]     int16  via access for class c (both layers)
  padIn[l]    int16  pad index+1 whose copper contains the cell centre (terminals)
"""
import math
import numpy as np

MARGIN = 5.0    # um; cell sampling error of diagonal steps is ~p^2/(8*clearance) ≈ 2 um


def seg_dist(px, py, ax, ay, bx, by):
    dx, dy = bx - ax, by - ay
    L2 = dx * dx + dy * dy
    if L2 == 0:
        return np.hypot(px - ax, py - ay)
    t = np.clip(((px - ax) * dx + (py - ay) * dy) / L2, 0, 1)
    return np.hypot(px - ax - t * dx, py - ay - t * dy)


def poly_inside(px, py, pts):
    inside = np.zeros(px.shape, bool)
    n = len(pts)
    for i in range(n):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % n]
        cond = ((y1 > py) != (y2 > py))
        with np.errstate(divide='ignore', invalid='ignore'):
            xi = x1 + (py - y1) * (x2 - x1) / (y2 - y1)
        inside ^= cond & (px < xi)
    return inside


def shape_dist(s, px, py):
    """signed-ish distance: <=0 inside copper, >0 distance to copper edge."""
    if s.kind == 'circle':
        return np.hypot(px - s.cx, py - s.cy) - s.r
    if s.kind == 'path':
        d = np.full(px.shape, np.inf)
        pts = s.points
        if len(pts) == 1:
            pts = pts * 2
        for a, b in zip(pts[:-1], pts[1:]):
            d = np.minimum(d, seg_dist(px, py, a[0], a[1], b[0], b[1]))
        return d - s.width / 2
    pts = s.points
    d = np.full(px.shape, np.inf)
    for i in range(len(pts)):
        a, b = pts[i], pts[(i + 1) % len(pts)]
        d = np.minimum(d, seg_dist(px, py, a[0], a[1], b[0], b[1]))
    ins = poly_inside(px, py, pts)
    return np.where(ins, -d, d)


class Grid:
    def __init__(self, d, pitch=50.0):
        self.d = d
        self.pitch = p = pitch
        bx = [x for x, _ in d.boundary]
        by = [y for _, y in d.boundary]
        self.x0 = math.floor(min(bx) / p) * p
        self.y0 = math.floor(min(by) / p) * p
        self.W = int(math.ceil((max(bx) - self.x0) / p))
        self.H = int(math.ceil((max(by) - self.y0) / p))
        self.L = len(d.layers)
        assert 1 <= self.L <= 8, 'up to 8 copper layers'
        self.layer_idx = {n: i for i, n in enumerate(d.layers)}
        self.ncls = len(d.classes)
        self._build()

    def cell_xy(self, i, j):
        return self.x0 + (i + 0.5) * self.pitch, self.y0 + (j + 0.5) * self.pitch

    def to_cell(self, x, y):
        return int((x - self.x0) / self.pitch), int((y - self.y0) / self.pitch)

    def _window(self, bb, grow):
        p = self.pitch
        i0 = max(0, int((bb[0] - grow - self.x0) / p) - 1)
        j0 = max(0, int((bb[1] - grow - self.y0) / p) - 1)
        i1 = min(self.W, int((bb[2] + grow - self.x0) / p) + 2)
        j1 = min(self.H, int((bb[3] + grow - self.y0) / p) + 2)
        if i1 <= i0 or j1 <= j0:
            return None
        xs = self.x0 + (np.arange(i0, i1) + 0.5) * p
        ys = self.y0 + (np.arange(j0, j1) + 0.5) * p
        X, Y = np.meshgrid(xs, ys)
        return (slice(j0, j1), slice(i0, i1)), X, Y

    @staticmethod
    def _stamp(grid, sl, mask, label):
        g = grid[sl]
        if label < 0:
            g[mask] = -1
            return
        cur = g[mask]
        cur = np.where(cur == 0, label, np.where(cur == label, label, -1))
        g[mask] = cur

    def _build(self):
        d, H, W, C = self.d, self.H, self.W, self.ncls
        cls = d.classes
        L = self.L
        self.padT = np.zeros((C, L, H, W), np.int16)
        self.padV = np.zeros((C, H, W), np.int16)
        self.padIn = np.zeros((L, H, W), np.int16)
        maxgrow = max(c['clearance'] + max(c['width'] / 2, c['via_r']) for c in cls) + MARGIN

        # pads
        for pi, pad in enumerate(d.pads):
            label = pad.net + 1 if pad.net >= 0 else -1
            smd = len(pad.layers) == 1
            for s in pad.shapes:
                if s.layer not in self.layer_idx:
                    continue
                l = self.layer_idx[s.layer]
                win = self._window(s.bbox(), maxgrow)
                if win is None:
                    continue
                sl, X, Y = win
                dist = shape_dist(s, X, Y)
                ins = dist <= 0
                if pad.ref not in ('VIA', 'WIRE'):
                    pin = self.padIn[l][sl]
                    pin[ins & (pin == 0)] = pi + 1
                for c, cc in enumerate(cls):
                    self._stamp(self.padT[c, l], sl, dist < cc['clearance'] + cc['width'] / 2
                                + MARGIN, label)
                    gv = cc['clearance'] + cc['via_r'] + MARGIN
                    self._stamp(self.padV[c], sl, dist < gv, label)
                    if smd and label > 0:   # no via-in-pad on SMD pads
                        self._stamp(self.padV[c], sl, dist < cc['via_r'] + MARGIN, -1)

        # keepouts
        for k in d.keepouts:
            win = self._window(k.bbox(), maxgrow)
            if win is None:
                continue
            sl, X, Y = win
            dist = shape_dist(k, X, Y)
            ls = [self.layer_idx[k.layer]] if k.layer in self.layer_idx else list(range(self.L))
            for c, cc in enumerate(cls):
                for l in ls:
                    self._stamp(self.padT[c, l], sl, dist < cc['width'] / 2 + MARGIN, -1)
                self._stamp(self.padV[c], sl, dist < cc['via_r'] + MARGIN, -1)

        # board edge (KiCad min_copper_edge_clearance, default 0.2 mm if unknown)
        edge = getattr(d, 'edge_clearance', 200.0)
        xs = self.x0 + (np.arange(W) + 0.5) * self.pitch
        ys = self.y0 + (np.arange(H) + 0.5) * self.pitch
        X, Y = np.meshgrid(xs, ys)
        bd = shape_dist(type('S', (), {'kind': 'poly', 'points': d.boundary})(), X, Y)
        # bd <= 0 inside the outline; distance to edge = -bd
        for c, cc in enumerate(cls):
            for l in range(L):
                self.padT[c, l][-bd < edge + cc['width'] / 2 + MARGIN] = -1
            self.padV[c][-bd < edge + cc['via_r'] + MARGIN] = -1

        # power layers: no tracks; a plane net reaches its plane with vias (plane jobs)
        self.plane_layer = {}           # net -> layer index
        for net, lname, sh in getattr(d, 'planes', []):
            if lname in self.layer_idx and net >= 0:
                self.plane_layer[net] = self.layer_idx[lname]
        for l, lt in enumerate(getattr(d, 'layer_types', ['signal'] * L)):
            planes = [(n, sh) for n, ln, sh in getattr(d, 'planes', [])
                      if ln == d.layers[l] and n >= 0]
            if lt != 'power' and not planes:
                continue
            for c in range(C):
                t = self.padT[c, l]
                if planes and lt == 'power':
                    n, sh = planes[0]
                    inside = shape_dist(sh, X, Y) <= 0
                    lab = n + 1
                    self.padT[c, l] = np.where(inside & ((t == 0) | (t == lab)), lab, -1)
                elif lt == 'power':
                    self.padT[c, l] = -1

    def stats(self):
        return dict(W=self.W, H=self.H, cells=self.W * self.H * 2,
                    blocked_T0=float((self.padT[0] < 0).mean()))
