"""Route a .kicad_pcb file without the GUI. Run it with KiCad's Python (it needs pcbnew):

  PY=/Applications/KiCad/KiCad.app/Contents/Frameworks/Python.framework/Versions/Current/bin/python3
  $PY kicad/plugins/route_cli.py board.kicad_pcb -o routed.kicad_pcb [--clear] [--tries 3] [--max-time 300]

The router itself runs in $METALROUTER_PYTHON or the plugin's environment (--setup creates it).
"""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ['METALROUTER_CLI'] = '1'

import pcbnew  # noqa: E402

from plugins import core, env  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('board')
    ap.add_argument('-o', '--out', required=True)
    ap.add_argument('--tries', type=int, default=core.DEFAULTS['tries'])
    ap.add_argument('--max-time', type=int, default=core.DEFAULTS['max_time'])
    ap.add_argument('--via-cost', type=float, default=core.DEFAULTS['via_cost'])
    ap.add_argument('--clear', action='store_true', help='remove unlocked tracks and vias first')
    ap.add_argument('--no-stitching', action='store_true', help='with --clear: remove stitching vias too')
    ap.add_argument('--no-planes', action='store_true', help='route every zone net with tracks')
    ap.add_argument('--no-refill', action='store_true')
    ap.add_argument('--python', help='Python with numpy + PyObjC Metal for the router')
    ap.add_argument('--setup', action='store_true', help='create the plugin environment if missing')
    a = ap.parse_args()

    py = a.python or env.find_python()
    if not py and a.setup:
        py = env.install()
    if not py:
        print('no Python with numpy + Metal: pass --python, set METALROUTER_PYTHON or use --setup')
        return 2
    # pcbnew rewrites <name>.kicad_pro with defaults when a board is loaded from another folder
    os.chdir(Path(a.board).resolve().parent)
    board = pcbnew.LoadBoard(str(Path(a.board).resolve()))
    job = core.RouteJob(board, dict(tries=a.tries, max_time=a.max_time, via_cost=a.via_cost, clear_tracks=a.clear,
                                    keep_stitching=not a.no_stitching, inner_planes=not a.no_planes,
                                    refill_zones=not a.no_refill), python=py)
    err = job.prepare()
    if err:
        print(err)
        return 1
    job.run(print)
    res = job.finish()
    if res.get('ok'):
        pcbnew.SaveBoard(str(Path(a.out).resolve()), board)
    print(core.summary(res))
    return 0 if res.get('ok') else 1


if __name__ == '__main__':
    try:
        rc = main()
    except BaseException:
        import traceback
        traceback.print_exc()
        rc = 1
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(rc)        # pcbnew crashes during interpreter teardown on macOS; skip it
