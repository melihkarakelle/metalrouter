"""MetalRouter for KiCad: the routing job (no GUI code here).

    job = RouteJob(board, options)
    error = job.prepare()        # GUI thread: optional track removal, Specctra DSN export + fix-ups
    code = job.run(on_line)      # any thread: runs MetalRouter in its own Python, streams its output
    result = job.finish()        # GUI thread: SES import, zone refill, numbers for the summary

MetalRouter needs numpy and PyObjC (Metal), which KiCad's bundled Python does not have, so the router runs
as a separate process in its own Python environment (see env.py).
"""

import json
import math
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import pcbnew

from . import env

DEFAULTS = {
    'tries': 2,
    'max_time': 300,
    'via_cost': 200,
    'clear_tracks': False,
    'keep_stitching': True,
    'inner_planes': True,
    'refill_zones': True,
}


def router_script():
    """metalrouter.py: bundled under plugins/router/ in the package, the repository root in a checkout."""
    here = Path(__file__).resolve().parent
    for p in (here / 'router' / 'metalrouter.py', here.parents[1] / 'metalrouter.py'):
        if p.is_file():
            return p
    return None


# ------------------------------------------------------------------ DSN text helpers
def _block_end(text, start):
    """index just after the ')' that closes the '(' at text[start] (quoted strings respected)."""
    depth, i, q = 0, start, False
    while i < len(text):
        c = text[i]
        if c == '"':
            q = not q
        elif not q:
            if c == '(':
                depth += 1
            elif c == ')':
                depth -= 1
                if depth == 0:
                    return i + 1
        i += 1
    raise ValueError('unbalanced DSN')


def _area(nums):
    xs, ys = nums[0::2], nums[1::2]
    n = len(xs)
    return abs(sum(xs[i] * ys[(i + 1) % n] - xs[(i + 1) % n] * ys[i] for i in range(n))) / 2.0


def _poly_numbers(block):
    """coordinates of the first '(polygon <layer> <aperture> x y ...)' or '(path <layer> <w> x y ...)' in block."""
    m = re.search(r'\((?:polygon|path)\s+(\S+)\s+([-\d.]+)\s+([-\d.\s]+)\)', block)
    if not m:
        return None, []
    nums = [float(v) for v in m.group(3).split()]
    return m.group(1), nums


def fix_dsn(text, inner_planes=True):
    """KiCad exports every copper zone as a Specctra plane, which a router reads as 'this net is already
    connected on that layer'. Keep a plane only where it really is a plane layer: an inner layer whose zone
    covers at least half of the board (that layer becomes a power layer: no tracks, pads drop to it with vias).
    Every other zone is removed for routing; its net gets tracks and the zone is refilled afterwards."""
    i = text.index('(boundary')
    _, bnums = _poly_numbers(text[i:_block_end(text, i)])
    board_area = _area(bnums) if len(bnums) >= 6 else 0.0
    layers = re.findall(r'\(layer\s+(\S+)\s*\(type\s+(\w+)\)', text)
    names = [n for n, _ in layers]
    outer = {names[0], names[-1]} if names else set()
    planes_kept, planes_dropped, power = [], [], set()
    out, pos = [], 0
    for m in re.finditer(r'\(plane\s', text):
        if m.start() < pos:
            continue
        end = _block_end(text, m.start())
        block = text[m.start():end]
        net = block.split()[1]
        layer, nums = _poly_numbers(block)
        frac = _area(nums) / board_area if board_area and len(nums) >= 6 else 0.0
        keep = inner_planes and layer not in outer and frac >= 0.5
        out.append(text[pos:m.start()])
        if keep:
            out.append(block)
            planes_kept.append((net, layer, round(frac, 2)))
            power.add(layer)
        else:
            planes_dropped.append((net, layer, round(frac, 2)))
        pos = end
    out.append(text[pos:])
    text = ''.join(out)
    for layer in power:
        text = re.sub(r'(\(layer\s+' + re.escape(layer) + r'\s*\(type\s+)\w+\)', r'\1power)', text)
    # a power-type layer without a plane would only block routing: make it a signal layer again
    for name, typ in layers:
        if typ == 'power' and name not in power:
            text = re.sub(r'(\(layer\s+' + re.escape(name) + r'\s*\(type\s+)power\)', r'\1signal)', text)
    return text, planes_kept, planes_dropped


def strip_wiring(text, keep_stitching=True):
    """'Remove existing tracks' without touching the board: drop unlocked wires and vias from the DSN
    (wiring). The SES import replaces every track and via anyway, and items that stay in the DSN are fixed
    obstacles that MetalRouter writes back. Locked items (type protect/fix) stay; with keep_stitching, vias
    that no wire touches (stitching / thermal vias) stay too. Returns (text, removed, kept)."""
    w = text.find('(wiring')
    if w < 0:
        return text, 0, 0
    end = _block_end(text, w)
    body = text[w + len('(wiring'):end - 1]
    items, i = [], 0
    while True:
        j = body.find('(', i)
        if j < 0:
            break
        k = _block_end(body, j)
        items.append(body[j:k])
        i = k
    ends = set()
    for it in items:
        if it.startswith('(wire'):
            _, nums = _poly_numbers(it)
            ends.update((round(nums[n]), round(nums[n + 1])) for n in range(0, len(nums) - 1, 2))
    keep, removed = [], 0
    for it in items:
        locked = re.search(r'\(type\s+(protect|fix)\)', it) is not None
        if not locked and it.startswith('(via') and keep_stitching:
            m = re.match(r'\(via\s+"[^"]*"\s+(-?[\d.]+)\s+(-?[\d.]+)', it) or \
                re.match(r'\(via\s+\S+\s+(-?[\d.]+)\s+(-?[\d.]+)', it)
            if m:
                x, y = round(float(m.group(1))), round(float(m.group(2)))
                locked = not any(abs(x - a) <= 2 and abs(y - b) <= 2 for a, b in ends)
        if locked:
            keep.append(it)
        else:
            removed += 1
    new = '(wiring\n    ' + '\n    '.join(keep) + '\n  )'
    return text[:w] + new + text[end:], removed, len(keep)


def import_ses(board, path, in_editor):
    """Inside the PCB editor the one-argument form imports through the editor frame, which keeps its state
    (selection, ratsnest, undo bookkeeping) consistent. Headless, the board form is used."""
    if in_editor:
        try:
            return bool(pcbnew.ImportSpecctraSES(str(path)))
        except TypeError:
            pass
    return bool(pcbnew.ImportSpecctraSES(board, str(path)))


# ------------------------------------------------------------------ the job
class RouteJob:
    def __init__(self, board, options=None, python=None, in_editor=False):
        self.board = board
        self.opt = {**DEFAULTS, **(options or {})}
        self.python = python
        self.in_editor = in_editor
        self.proc = None
        self.cancelled = False
        self.work = Path(tempfile.mkdtemp(prefix='metalrouter_'))
        self.dsn = self.work / 'board.dsn'
        self.ses = self.work / 'board.ses'
        self.report = self.work / 'report.json'
        self.notes = []

    # --- GUI thread
    def prepare(self):
        if sys.platform != 'darwin':
            return 'MetalRouter needs macOS with an Apple GPU (Metal).'
        if router_script() is None:
            return 'metalrouter.py was not found next to the plugin.'
        self.python = self.python or env.find_python()
        if not self.python:
            return 'NO_PYTHON'
        self.edge_um = max(0, int(round(self.board.GetDesignSettings().m_CopperEdgeClearance / 1000.0)))
        # the plugin never deletes board items itself: KiCad's action-plugin undo bookkeeping would then touch
        # freed objects and crash the editor. The SES import replaces the tracks.
        if not pcbnew.ExportSpecctraDSN(self.board, str(self.dsn)):
            return 'KiCad could not export the Specctra DSN file.'
        text, kept, dropped = fix_dsn(self.dsn.read_text(), self.opt['inner_planes'])
        if self.opt['clear_tracks']:
            text, n_rm, n_keep = strip_wiring(text, self.opt['keep_stitching'])
            self.notes.append(f'existing tracks: {n_rm} unlocked items rerouted, {n_keep} locked/stitching kept')
        self.dsn.write_text(text)
        for net, layer, frac in kept:
            self.notes.append(f'{layer}: plane of {net} ({frac:.0%} of the board), pads reach it with vias')
        if dropped:
            self.notes.append(f'{len(dropped)} zone(s) routed with tracks and refilled afterwards')
        return None

    def args(self):
        edge_um = self.edge_um
        return [self.python, '-u', str(router_script()), '-de', str(self.dsn), '-do', str(self.ses),
                f'--tries={int(self.opt["tries"])}', f'--max-time={int(self.opt["max_time"])}',
                f'--via-cost={float(self.opt["via_cost"])}', f'--edge-clearance={edge_um}',
                f'--report={self.report}']

    # --- worker thread
    def run(self, on_line=print):
        cmd = self.args()
        on_line(' '.join(Path(c).name if i < 3 else c for i, c in enumerate(cmd)))
        self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                     cwd=str(self.work), bufsize=1, env=env.clean_env())
        for line in self.proc.stdout:
            line = line.rstrip()
            if line:
                on_line(line)
        return self.proc.wait()

    def cancel(self):
        self.cancelled = True
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()

    # --- GUI thread
    def finish(self):
        if self.cancelled or not self.ses.is_file():
            return dict(ok=False, message='Stopped: the board was not changed.' if self.cancelled
                        else 'MetalRouter did not write a result; see the log.')
        if not import_ses(self.board, self.ses, self.in_editor):
            return dict(ok=False, message='KiCad could not import the routing result.')
        if self.opt['refill_zones']:
            zones = [self.board.GetArea(i) for i in range(self.board.GetAreaCount())]
            if zones:
                pcbnew.ZONE_FILLER(self.board).Fill(zones)
        rep = json.loads(self.report.read_text()) if self.report.is_file() else {}
        open_kicad = None
        try:
            self.board.BuildConnectivity()
            open_kicad = self.board.GetConnectivity().GetUnconnectedCount(False)
        except Exception:
            pass
        return dict(ok=True, report=rep, open_kicad=open_kicad, notes=self.notes)


def summary(result):
    if not result.get('ok'):
        return result.get('message', 'failed')
    r = result['report']
    lines = []
    if r:
        lines.append(f'MetalRouter: {r["connections"] - r["unrouted"]}/{r["connections"]} connections routed, '
                     f'{r["vias"]} vias, {r["total_s"]:.0f} s')
        for net, a, b in r.get('unrouted_list', [])[:10]:
            lines.append(f'  unrouted: {net} {a} - {b}')
    if result.get('open_kicad') is not None:
        lines.append(f'Open connections in KiCad after the zone refill: {result["open_kicad"]}')
    lines += result.get('notes', [])
    lines.append('Run the DRC to check the result. KiCad cannot undo the import: use File > Revert if needed.')
    return '\n'.join(lines)
