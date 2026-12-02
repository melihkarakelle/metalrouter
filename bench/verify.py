"""Import a SES into a copy of the board, refill zones, run KiCad DRC and summarise.

Run with KiCad's python from the bench folder:
  KPY verify.py <board.kicad_pcb> <in.ses> <out.kicad_pcb>
"""
import collections
import json
import os
import subprocess
import sys

import pcbnew

src, ses, out = sys.argv[1:4]
b = pcbnew.LoadBoard(src)
# ImportSpecctraSES replaces every track and via on the board
ok = pcbnew.ImportSpecctraSES(b, ses)
if not ok:
    sys.exit('SES import failed')
pcbnew.ZONE_FILLER(b).Fill(b.Zones())
tracks = [t for t in b.GetTracks() if t.GetClass() == 'PCB_TRACK']
vias = [t for t in b.GetTracks() if t.GetClass() == 'PCB_VIA']
length = sum(t.GetLength() for t in tracks) / 1e6
pcbnew.SaveBoard(out, b)
rep = os.path.splitext(out)[0] + '_drc.json'
cli = '/Applications/KiCad/KiCad.app/Contents/MacOS/kicad-cli'
subprocess.run([cli, 'pcb', 'drc', '--format', 'json',
                '--severity-error', '-o', rep, out], capture_output=True)
r = json.load(open(rep))
cnt = collections.Counter(v['type'] for v in r.get('violations', []))
unc = r.get('unconnected_items', [])
unc_nets = collections.Counter()
for u in unc:
    for it in u.get('items', [])[:1]:
        unc_nets[it.get('description', '').split('[')[-1].split(']')[0]] += 1
non_gnd = sum(v for k, v in unc_nets.items() if 'GND' not in k)
print(json.dumps(dict(tracks=len(tracks), vias=len(vias), length_mm=round(length, 1),
                      violations=dict(cnt), unconnected=len(unc), unconnected_non_gnd=non_gnd,
                      unconnected_nets=dict(unc_nets))))

import os as _os, sys as _sys
_sys.stdout.flush(); _sys.stderr.flush()
_os._exit(0)   # pcbnew segfaults during interpreter teardown (macOS crash dialog)
