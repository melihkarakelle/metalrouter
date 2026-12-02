"""Make an unrouted copy of a KiCad board and export its DSN (run with KiCad's python
from inside the bench/<name> folder that holds the copied .kicad_pcb/.kicad_pro).

  KPY prep.py <board.kicad_pcb>   -> unrouted.kicad_pcb, board.dsn, edge.txt
"""
import sys

import pcbnew

b = pcbnew.LoadBoard(sys.argv[1])
gnd = {'GND', '/GND'}
for t in list(b.GetTracks()):
    if t.GetClass() == 'PCB_VIA' and t.GetNetname() in gnd:
        continue          # stitching / thermal vias stay
    b.Remove(t)
for z in list(b.Zones()):
    b.Remove(z)         # route before pouring (pours become DSN planes that block fastroute)
pcbnew.SaveBoard('unrouted.kicad_pcb', b)
pcbnew.ExportSpecctraDSN(b, 'board.dsn')
print('tracks left', len(b.GetTracks()))

import os as _os, sys as _sys
_sys.stdout.flush(); _sys.stderr.flush()
_os._exit(0)   # pcbnew segfaults during interpreter teardown (macOS crash dialog)
