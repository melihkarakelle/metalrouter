# metalrouter vs fastroute (2026-11-30, Mac with M4, 10 cores)

Same DSN for both routers, exported from an unrouted copy of each board (tracks and copper pours removed,
GND thermal vias kept): `bench/prep.py`. fastroute 0.1.13 runs with the usual flags
(`--max-time=300 --no-neckdown-classes=kicad_default,Power --multi-start=8`). metalrouter runs with
the settings of that day (`--via-cost 80 --dir-penalty 0.3`, no via phases). Both SES files were imported into KiCad 10 and checked with `kicad-cli pcb drc`
(`bench/verify.py`). GND is left to the pours in both cases, so GND "unconnected" items are not counted.

| board | router | time | unrouted (non-GND) | routing DRC errors | vias | track length |
|---|---|---|---|---|---|---|
| AltiLoc_433_LORA (79 conn.) | fastroute | 6.2 s | 1 | 1 short, 32 track width, 1 mask bridge | 40 | 202 mm |
| | MetalRouter | **1.3 s** | 1 | **0** | 60 | 256 mm |
| AltiLoc_433_LORA_2Way (94) | fastroute | **2.2 s** | **0** | 25 track width | 65 | 246 mm |
| | MetalRouter | 2.4 s | 3 | **0** | 90 | 307 mm |
| SkyLink_24 (118) | fastroute | 28.5 s | 3 | 1 track width | 116 | 420 mm |
| | MetalRouter | **1.2 s** | **0** | **0** | 139 | 502 mm |
| private board (276) | fastroute | 300 s (time limit) | 2 | 2 track width | 183 | 2563 mm |
| | MetalRouter | **13–17 s** | 1–4 (varies by run) | **0** | 300–330 | 2440–2550 mm |

Not counted as routing errors: courtyard overlaps, connector / antenna pads at the board edge
(`copper_edge_clearance`), thermal-relief warnings. These are the same in both results and come from placement.

fastroute's `track_width` errors are neck-downs below the board's 0.127 mm minimum.

## What the GPU time goes into (private board)

- Grid build (python/numpy) ≈ 1.2 s, Metal compile ≈ 0.1 s.
- First iteration, all 276 connections in parallel: ≈ 0.2 s (16 sweeps over 11 M region cells).
- Every later iteration reroutes 5–100 connections: 0.05–0.4 s. Most of the time goes into the tail, where a few
  connections at the QFN fan-out keep negotiating.

## Run variance

private board with seeds 1–3: 274, 271, 274 of 276 connections. Small boards are stable.

## Via reduction (later the same day)

Version with the via phases (renegotiation + via removal, `--via-cost 200`, `--tries 3`). Board: the current
private 276-connection test board, same DSN for both routers.

| router | time | connections | routed vias* | track length | routing DRC errors |
|---|---|---|---|---|---|
| fastroute 0.1.13 | 218 s | 275/276 | 151 | 2322 mm | 0 |
| MetalRouter before the via phases | 6.5–11 s per try | 273–276 | 270–300 | 2340–2390 mm | 0 |
| MetalRouter with via phases, 3 tries | 79 s (25–28 s per try) | **276/276** (all 3 tries) | **182** (best), 203, 240 | **2314 mm** | 0 |

\* without the 9 fixed GND vias, which are in both results.

Small boards with the via phases (1 try each): AltiLoc_433_LORA 60 → 52 vias (KiCad count), SkyLink_24
139 → 131, AltiLoc_433_LORA_2Way 90 → 89. An older, harder revision of the private board: 3 tries gave 273–274/276
with 201–253 vias. Completion on that DSN varies by seed.

## 4 layers (private board, 4-layer version, 2026-11-30)

Stackup: F.Cu signals | In1.Cu solid GND plane (DSN `power` layer with a GND `plane`) | In2.Cu signals | B.Cu signals.
Same DSN for both routers. MetalRouter: 2–8 layer support, GND pads join the
In1 plane with a via each.

| router | time | connections | vias* | track length | DRC (after SES import, zones refilled) |
|---|---|---|---|---|---|
| fastroute 0.1.13 (`--max-time=480 --multi-start=12`) | 344 s | all | 144 | 2143 mm | 0 errors, 0 unconnected |
| MetalRouter, 1 try | 52 s | 271/272 | 196 | 1863 mm | 0 errors, 1 unconnected |
| MetalRouter, `--tries 3` (best: first try, 58 s) | 177 s | **272/272** | 194 | **1886 mm** | **0 errors, 0 unconnected** |
| MetalRouter + shared GND plane vias (`--plane-share 4000`, `--tries 3`) | 152 s (44–59 s per try) | **272/272** (all 3) | **149** (163, 172) | 2167 mm | **0 errors, 0 unconnected** |

\* without the 9 fixed GND vias. Tracks per layer (MetalRouter): F.Cu 1746, In1.Cu 0,
In2.Cu 152, B.Cu 96 segments.

The difference in vias was all GND: signal vias were about equal (≈125 both), but MetalRouter gave every GND pad its
own via into In1 (69 vs fastroute's 20). With the shared plane vias it uses ≈ 21–30 GND vias.
