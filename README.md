# MetalRouter — PCB autorouter on the Apple GPU (prototype)

A grid-based, negotiated-congestion (PathFinder) router for KiCad boards with 2–8 copper layers. The heavy part runs as
Metal compute kernels on the Mac's GPU. It reads the same Specctra `.dsn` that fastroute/Freerouting read
and writes a `.ses` that KiCad imports.

Started 2026-11-30 as an experiment: would an M4 GPU route faster than
[fastroute](https://github.com/parisxmas/fastroute) on the CPU? This is an independent implementation; no
fastroute/Freerouting code is used.

## KiCad plugin

Route straight from the PCB editor: **[kicad/README.md](kicad/README.md)**. Download
`MetalRouter-kicad-<version>.zip` from the [releases](https://github.com/melihkarakelle/metalrouter/releases)
and install it with KiCad's **Plugin and Content Manager → Install from File…**; it shows up under
**Tools → External Plugins → MetalRouter**.

## Install (macOS, Apple Silicon)

```bash
git clone https://github.com/melihkarakelle/metalrouter && cd metalrouter
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
```

## Use

```bash
.venv/bin/python metalrouter.py -de board.dsn -do board.ses --edge-clearance 200 --tries 3 --report r.json
```

- `--edge-clearance` is KiCad's `min_copper_edge_clearance` in µm (the DSN doesn't carry it).
- `--pitch` grid pitch in µm (default 50). Pads don't have to sit on the grid.
- `--tries N` routes N times with different seeds (the GPU sweeps are not deterministic, completion and via
  count vary from run to run) and keeps the best result: fewest unrouted, then fewest vias. Each try is
  ~25–40 s on a 276-connection board.
- `--via-cost` (default 200, in grid cells ≈ 10 mm of track). `--no-via-opt` skips the via phases below,
  `--no-reneg` skips the via renegotiation (a quick estimate: ~2.5 s instead of ~15 s on a 4-layer board).
- `--plane-share R` (µm, default 4000): spacing of the plane-via hierarchy above. 0 = one via per pad.
- `--steiner` (experimental, off): a connection may end on a lower-level track of its own net.
- Export the DSN / import the SES with pcbnew as for fastroute. **The SES import replaces every track and via
  on the board**; fixed wiring from the DSN (e.g. GND thermal vias) is written back into the SES so it survives.


## How it works

1. `dsn.py` parses the DSN (structure, padstacks, images, placement incl. back side, nets, classes, fixed
   wiring) and writes the SES.
2. `grid.py` rasterises the board on a 50 µm grid, one plane per copper layer. For every net class it builds access grids:
   which net may put a track centre / via centre on each cell (exact distance to pad copper + clearance +
   half width, board edge, keepouts).
   Layers of type `power` carry no tracks. A net with a DSN `plane` on such a layer (e.g. a solid GND plane on
   In1.Cu) is not routed pad to pad: its pads reach the plane in three levels. Leaders (≥ 2.4 R apart) drop
   their own via; the next level (≥ 1.2 R apart) and then the rest may instead join a lower-level pad, its
   track, a fixed via or a pad that already sits on the plane, whichever is cheaper. This shares vias.
3. Every other net becomes MST pad-to-pad connections ("jobs"). Each job gets a bounding region around its two pads.
4. GPU, per iteration (`kernels.metal`):
   - `prep`: per-cell cost for each job = (1 + history) × (1 + present × number of *other* nets whose
     clearance zone covers the cell), plus via cost. Occupancy is a bitmask per cell (one bit per net), so
     a net never conflicts with itself.
   - `sweep_h` / `sweep_v`: shortest-path relaxation for all jobs at once. Rows are solved by one SIMD-group
     each as a (min,+) prefix scan; columns run 32 adjacent columns per SIMD-group with the previous row in
     registers. 8-way moves (45°) and layer changes through any number of layers (through vias). Repeated until nothing improves (typically 15–35 sweeps).
   - `backtrace`: walks each job back from its cheapest target cell (prefers going straight on ties).
   - `stamp`: ORs each routed net's bit into every cell within its clearance distance (trace–trace,
     trace–via, via–via thresholds per class pair).
   - `conflicts`: flags path cells that sit inside another net's zone.
5. Host loop (PathFinder): add history cost on conflict cells, raise the present factor, reroute only one net
   of each conflicting pair. It stops when there are no conflicts or progress stalls. Leftover conflicts are
   dropped greedily, and dropped connections are retried one by one against hard obstacles.
6. Via reduction:
   - *Renegotiation*: every connection that uses vias negotiates again with 2.5× the via cost, starting from a
     high present factor so the others move out of the way. The best nearly-feasible state (≤ 5 conflicts) is
     finished with a short normal-cost negotiation of only the conflicting connections, then repaired. It is
     kept only if every connection is still routed and it has fewer vias. If 2.5× fails, 1.6× is tried.
   - *Via removal*: connections with vias are rerouted in groups with a very high via cost against hard
     obstacles. A new path is kept only if it has fewer vias, is ≤ 1.6× as long and conflicts with nothing.

Clearance thresholds between grid cells are exact. Diagonal segments sample with ≈2 µm error, covered by a
5 µm margin around pads. Every result below was checked with KiCad DRC after SES import.

## Results

See `bench/`: `bench/prep.py` makes an unrouted copy + DSN of a board (copy the `.kicad_pcb` and `.kicad_pro`
into `bench/<name>/` first), `bench/run.sh <name>` runs both routers and the KiCad DRC (set `FASTROUTE` to the
fastroute binary). The boards themselves are not in the repository. Results are in `bench/RESULTS.md`: on four real 2-layer boards it was 1–20× faster than
fastroute, with no routing DRC errors and similar or better completion. On a private 276-connection test board: 276/276
in 25–28 s per try (fastroute 275/276 in 218 s), 182 vias vs 151, same track length.

## Limits (prototype)

- Through vias only (no blind/buried). One width per net class, no neck-down, no diff pairs or length tuning.
- Power layers are either a plane (one net) or empty; split planes are not supported.
- Multi-pin nets are routed as MST pad-to-pad connections. Even after the via phases it places ~1.2× the
  vias of fastroute on the private board.
- No optimiser pass: the geometry is grid 0/45/90°, with more short segments than fastroute.
- GND is routed with tracks if it is in the DSN, like fastroute.

## Acknowledgements

MetalRouter was inspired by and benchmarked against **[fastroute](https://github.com/parisxmas/fastroute)** by
Baris Akin, a fast Rust port of the [Freerouting](https://github.com/freerouting/freerouting) autorouter
(GPL-3.0). fastroute set the bar for this project: its DSN/SES workflow with KiCad, its command-line options
and its benchmark-driven development were the model here. All comparisons in `bench/RESULTS.md` are against
fastroute 0.1.13.

The KiCad plugin in `kicad/` follows the structure of the fastroute KiCad plugin (PCM package, options
dialog, progress window, headless `route_cli.py`); its code is new.

MetalRouter shares no code with fastroute or Freerouting. The grid PathFinder approach follows
McMurchie & Ebeling, "PathFinder: A Negotiation-Based Performance-Driven Router for FPGAs" (1995).

## License

MIT — see `LICENSE`.
