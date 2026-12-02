# MetalRouter for KiCad

<img src="resources/icon_256.png" width="96" align="right" alt="MetalRouter icon">

A KiCad PCB editor plugin that autoroutes the board with MetalRouter on the Mac GPU. It uses KiCad's
Specctra exchange (export DSN, route, import SES) and adds the steps that make the result usable in KiCad:
zone handling, plane layers, stitching vias and a zone refill.

macOS only (Apple Silicon or any Mac with a Metal GPU). KiCad 8, 9 and 10 (classic `pcbnew` action-plugin API).

The plugin's structure (PCM package, options dialog, progress window, headless `route_cli.py`) follows the
[fastroute KiCad plugin](https://github.com/parisxmas/fastroute/tree/main/integrations/kicad) by Baris Akin.
The code is new and MIT licensed.

## Install

1. Download `MetalRouter-kicad-<version>.zip` from the
   [releases](https://github.com/melihkarakelle/metalrouter/releases), or build it: `kicad/package.sh`
   (writes `dist/MetalRouter-kicad-<version>.zip`).
2. In KiCad: **Plugin and Content Manager → Install from File…** and pick the zip.
3. In the PCB editor: **Tools → External Plugins → MetalRouter** (also a toolbar button).

On the first run the plugin asks to create its Python environment. MetalRouter needs numpy and PyObjC (Metal),
which KiCad's own Python does not have, so the router runs as a separate process in
`~/Library/Application Support/MetalRouter/venv`. The plugin creates it with the system Python 3.9+ (Xcode
command line tools, python.org or Homebrew) and installs `numpy` and `pyobjc-framework-Metal` from PyPI
(about 30 MB). To use a Python you already have, set `METALROUTER_PYTHON` to it.

## Options

| Option | Default | What it does |
|---|---|---|
| Tries | 2 | Each try routes the whole board with another seed; the result with the fewest unrouted connections, then the fewest vias, is kept. |
| Time limit per try | 300 s | Stops the negotiation of one try. |
| Via cost | 200 | Higher values trade track length for fewer vias. |
| Remove existing unlocked tracks and vias first | off | Locked tracks and vias always stay. Tracks that stay are fixed obstacles; they are written back unchanged. |
| Keep stitching vias | on | With the option above: vias that no track ends on (GND stitching, thermal vias) are kept. |
| Use inner copper zones as planes | on | An inner layer whose zone covers at least half of the board becomes a plane layer: no tracks there, and pads of that net reach it with vias. Nearby pads share one plane via. |
| Refill zones afterwards | on | All zones are refilled after the import. |

How zones are handled: KiCad exports every copper zone as a Specctra *plane*, which a router reads as "this net is
already connected on that layer". The plugin keeps a plane only where it is one (the inner-layer rule above);
every other zone is taken out of the routing problem, its net is routed with tracks, and the zone is refilled.

The routing log is shown while the router runs; **Stop** ends the run and leaves the board unchanged. The
summary afterwards shows the router's numbers (routed connections, vias, time, any unrouted connection) and the
open connections KiCad counts after the refill. KiCad cannot undo an imported routing result: save before
routing and use **File → Revert** to go back.

## Headless use

`plugins/route_cli.py` routes a `.kicad_pcb` file without the GUI. Run it with KiCad's Python:

```sh
PY=/Applications/KiCad/KiCad.app/Contents/Frameworks/Python.framework/Versions/Current/bin/python3
$PY kicad/plugins/route_cli.py board.kicad_pcb -o routed.kicad_pcb --clear --tries 3
```

Options: `--tries`, `--max-time`, `--via-cost`, `--clear`, `--no-stitching`, `--no-planes`, `--no-refill`,
`--python PATH` (router Python), `--setup` (create the plugin's environment if it is missing).

## Tested

| Board | Result (KiCad 10 DRC on the imported result) |
|---|---|
| 2 layers, 118 connections, zones on both sides | 118/118 routed, 24 vias, 4–8 s; no new DRC errors, 0 unconnected |
| 4 layers with a solid inner GND zone, 272 connections | 272/272 routed, 157 vias, 47 s per try; 0 DRC errors, 0 unconnected |

## Known limitations

- macOS only (Metal). Through vias only; one track width per net class (no neck-down, differential pairs or
  length matching).
- `.kicad_dru` custom rules are not read; clearances and widths come from the net classes in the Specctra export.
- Copper texts are not exported by KiCad's Specctra export, so tracks may run under them.
