# MetalRouter — PCB autorouter on the Apple GPU (prototype)

A grid-based, negotiated-congestion (PathFinder) router for KiCad boards with 2–8 copper layers. The heavy part runs as
Metal compute kernels on the Mac's GPU. It reads the same Specctra `.dsn` that fastroute/Freerouting read
and writes a `.ses` that KiCad imports.

## Why it exists

I use Baris Akin's **[fastroute](https://github.com/parisxmas/fastroute)** to autoroute my KiCad boards: a fast
Rust port of Freerouting that is much quicker than the Java original. It routes on the CPU, and on dense boards a
run still took minutes. That made me ask whether the GPU in an Apple Silicon Mac could do the search part of
routing in parallel. MetalRouter is the answer I built (2026-11-30): inspired by fastroute and benchmarked against
it on the same boards, but a different algorithm and an independent implementation (no fastroute or
Freerouting code).

What runs in parallel:

- **All connections of an iteration at once.** Each PathFinder iteration routes every connection that needs
  (re)routing in one GPU dispatch: each connection gets its own search region, and the shortest-path sweeps of all
  regions run side by side on the GPU.
- **Inside each search.** A row of a region is solved by one SIMD-group as a (min,+) prefix scan; columns run
  32 per SIMD-group with the previous row kept in registers. Congestion stamping and conflict detection are
  kernels over the whole grid too.
- The CPU only builds the grid, picks which connections to reroute and writes the result.

fastroute is parallel in a different way: its autorouter and optimizer passes run on several CPU cores, and
`--multi-start` reruns the autorouter with shuffled orders in parallel.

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

## MetalRouter vs fastroute

Same Specctra DSN for both routers, both results imported into KiCad 10 and checked with KiCad's DRC
(`bench/`). Mac with an M4 (10 CPU cores, 10 GPU cores), fastroute 0.1.13 with
`--max-time=300 --no-neckdown-classes=kicad_default,Power --multi-start=8`. The boards are my own designs and
are not in the repository.

**2-layer boards, first prototype** (no via reduction yet):

| Board | fastroute | MetalRouter | Speed-up |
|---|---|---|---|
| 79 connections | 6.2 s, 1 unrouted, 40 vias, 34 routing DRC errors¹ | **1.3 s**, 1 unrouted, 60 vias, **0 errors** | 4.8× |
| 94 connections | **2.2 s, 0 unrouted**, 65 vias, 25 errors¹ | 2.4 s, 3 unrouted, 90 vias, **0 errors** | 0.9× |
| 118 connections | 28.5 s, 3 unrouted, 116 vias, 1 error¹ | **1.2 s, 0 unrouted**, 139 vias, **0 errors** | 24× |
| 276 connections | 300 s (time limit), 2 unrouted, 183 vias, 2 errors¹ | **13–17 s**, 1–4 unrouted, 300–330 vias, **0 errors** | ~20× |

**Current version** (via renegotiation and via removal, best of 3 tries):

| Board | fastroute | MetalRouter | Speed-up |
|---|---|---|---|
| 2 layers, 276 connections | 218 s, 275/276, 151 vias², 2322 mm | **79 s (25–28 s per try), 276/276**, 182 vias², **2314 mm** | 2.8× (8× per try) |
| 4 layers, inner GND plane, 272 connections | 344 s, all routed, **144 vias**², **2143 mm** | **152 s (44–59 s per try), 272/272**, 149 vias², 2167 mm | 2.3× (6–8× per try) |

Both results of the current version: 0 routing DRC errors, 0 unconnected items after the zone refill.

¹ fastroute's errors are almost all `track_width`: neck-downs below the board's 0.127 mm minimum with the flags
above. ² Without 9 fixed GND vias that are in both results.

In short: one MetalRouter try is 6–25× faster than a fastroute run on the larger boards, and after the via work
the results are close (3–21 % more vias, same completion, about the same track length). fastroute is the more
complete router: it has an optimizer, neck-down, differential pairs, length matching and controlled impedance,
which MetalRouter does not. Full tables, run-to-run variance and where the GPU time goes: `bench/RESULTS.md`.

Reproduce: `bench/prep.py` makes an unrouted copy + DSN of a board (copy the `.kicad_pcb` and `.kicad_pro` into
`bench/<name>/` first), `bench/run.sh <name>` runs both routers and the KiCad DRC (set `FASTROUTE` to the
fastroute binary).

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
