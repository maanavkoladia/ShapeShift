# RTL operand-delivery study: when does the configurable fabric win?

The first RTL result looked contradictory. On the (8,4,8) fixture, four-way
split cut the kernel from 30 to 14 enabled clocks, yet the full shared-port
job took 85 cycles against 77 on the fixed array. This study measures when
that result flips and why.

All numbers come from **RTL simulation** (Verilator) of the same `ss_fabric`
source used in [../RESULTS.md](../RESULTS.md). Every run is functionally
checked against `systolic.Simulator`: outputs, per-cycle MAC map, enabled
clocks and stall accounting. That covers 1,764 timed runs (4,271 jobs). No
routed timing exists yet (priority 3 needs a full Vivado install), so all
comparisons assume a common clock.

```bash
python3 rtl/study/run_study.py        # ~1 minute; writes results/rtl/
```

## What was added to the RTL and testbench

- **Multicast operand writes.** Each write lane gets an `a_wr_mcast` /
  `b_wr_mcast` bit. One source transfer is then delivered to both edge banks
  at the same row/column and address. This feeds the two row-split cores
  the same B, the two column-split cores the same A, and four-way cores
  both.
  - The cost is one bit per lane and a second bank write enable.
  - The fixed design ignores the bit.
  - The regression checks source and delivered word counts, plus exact
    outputs, in `multicast_*` and random cases.
  - Breaking the second-bank write fails 60 checks.
- **Parameter `NWR`** (operand write lanes per port; default 1, synthesis
  uses 1). The study builds with `NWR=16`, so the testbench can model an
  operand link of P words/cycle with A and B sharing the link.
- **Word-rate result sink** (testbench ready kind 3). A 16-word token bucket
  refilled at W words/cycle accepts a beat only when it holds all of that
  beat's valid lanes. This gives both designs the same *word* service rate.
  A beat-based ready signal would give the split modes' 16-lane beats twice
  the bandwidth.
- **Per-cycle attribution.** Each cycle from the first operand word to the
  last accepted result is classified as one of `load`, `accept`, `switch`,
  `compute`, `out_stall` or `gap`. In every run the categories sum exactly
  to the total, with `gap` = 0.
- **Bug found and fixed.** `mac_fire` (debug and MAC counting only) could
  report a MAC on the first LOAD clock after a four-way job left stale
  tokens. It is now gated by `!load`. PE state was never affected.

Every run follows the same contract:

- The fabric starts idle in combined mode.
- Operands load only while the fabric is idle; there is no double
  buffering, so loading never overlaps compute.
- Each descriptor issues one K tile, and partial outputs leave the fabric
  for every K tile, because hardware accumulation doesn't exist yet.
- A mode request is issued before the operand writes.

## Study 1: multicast and port-rate sweep

Grid:

- Operand link P ∈ {0.5, 1, 2, 4, 8, 16} words/cycle.
- Result sink W ∈ {1, 2, 4, 8, 16} words/cycle.
- Variants: fixed, combined (on the configurable design), and row, column
  and four-way split, each with unicast and with multicast writes.
- Shapes: the (8,4,8) fixture, aligned (16,8,8), narrow-N (16,8,2) and
  short-K (16,2,8).

Data: [port_sweep.csv](../../results/rtl/port_sweep.csv).

### Why the fixture flips: the cycle breakdown

At P = 2, W = 8 (roughly the original prototype's port rate):

| Variant | Total | Load | Accept | Switch | Compute | Output stall | Source / delivered words |
|---|---:|---:|---:|---:|---:|---:|---:|
| fixed | 63 | 32 | 1 | 0 | 30 | 0 | 64 / 64 |
| combined (config) | 63 | 32 | 1 | 0 | 30 | 0 | 64 / 64 |
| row | 67 | 48 | 1 | 0 | 18 | 0 | 96 / 96 |
| row + multicast | **51** | 32 | 1 | 0 | 18 | 0 | 64 / 96 |
| column | 75 | 48 | 1 | 0 | 26 | 0 | 96 / 96 |
| column + multicast | 59 | 32 | 1 | 0 | 26 | 0 | 64 / 96 |
| four-way | 81 | 64 | 1 | 0 | 14 | 2 | 128 / 128 |
| four-way + multicast | **49** | 32 | 1 | 0 | 14 | 2 | 64 / 128 |

![cycle breakdown](../../results/rtl/port_breakdown_P2_W8.svg)

Load, not compute, sets the full-job time at prototype port rates:

- **Unicast duplicates operands.** Row split sends B twice, column split
  sends A twice, and four-way sends both twice. On the fixture, four-way
  saves 16 compute cycles but adds 32 load cycles at P = 2.
- **Multicast fixes this.** It brings the source words back to the fixed
  array's 64, so the kernel savings carry straight through: four-way goes
  from 81 to 49 cycles, 1.29× faster than fixed.
- **Margin over the threshold.** The handoff threshold was "save at least 9
  load cycles"; multicast saves 32.
- **Mode switch is free here.** The switch takes 1 cycle from request to
  ready. Operand loading also needs an idle fabric, so the switch always
  overlaps the first write cycle. Exposed switch cost was 0 in all 961
  requests (720 sweep + 241 replay).
- **Output side.** A four-way beat carries up to 16 lanes, so a sink slower
  than 16 words/cycle stalls the split modes (2 cycles here). It never
  stalls the fixed array's 8-lane beats at W ≥ 8.

### Where the flip happens

This table gives the smallest operand rate P (words/cycle) at which each
variant beats the fixed array on the fixture. "Never" means it loses at
every tested P up to 16.

| Variant | W=1 | W=2 | W=4 | W=8 | W=16 |
|---|---:|---:|---:|---:|---:|
| row (unicast) | 8 | 4 | 4 | 4 | 4 |
| column (unicast) | never | never | never | 16 | 16 |
| four-way (unicast) | 16 | 8 | 8 | 8 | 8 |
| row + multicast | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 |
| column + multicast | never | 0.5 | 0.5 | 0.5 | 0.5 |
| four-way + multicast | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 |

- **Unicast needs a fast link.** Unicast four-way needs P ≥ 8 to win. At
  P = 4, W = 8 it still loses, 49 to 47. Unicast row split needs P ≥ 4.
- **Multicast wins at every rate.** Four-way and row split with multicast
  win at every tested rate, including 0.5 words/cycle.

![fixture flip map](../../results/rtl/port_flip_fixture.svg)

Each heat map shows the fixed array's cycles divided by the best
configurable mode's cycles. The left panel allows unicast only; the right
panel allows multicast. Combined is always a candidate, so the configurable
design never does worse than a tie.

- **Unicast panel.** Fixed wins or ties for P ≤ 2. Splits win once
  P ≥ 4, in 14 of 30 cells, by up to 1.52×.
- **Multicast panel.** Configurable wins in all 30 cells, by 1.04× to
  1.84×; at W = 8 the range is 1.10× to 1.67×.
- **Output rate erodes the gain.** At P = 2, the multicast gain falls from
  1.34× (W = 16) to 1.09× (W = 1). The 64 results become the bottleneck for
  both designs, which caps what compute savings can show.

### Shape decides whether there is anything to win

The multicast panels for the other shapes:

- **short-K (16,2,8)** ([map](../../results/rtl/port_flip_short-K.svg)): the split
  modes win with multicast in all 30 cells, by 1.04× to 1.91×. Unicast row
  split already wins for P ≥ 2 at W ≥ 2.
- **aligned (16,8,8)** ([map](../../results/rtl/port_flip_aligned.svg)): no split
  helps. The configurable design falls back to combined and ties, except 6
  cells where it wins by at most 1.02×. With K = 8 on a split core (R = 4), four-way needs two
  serial K waves. Those waves bring two descriptors and twice the
  partial-output traffic. At P = 2, W = 8 four-way + multicast takes 146
  cycles against 135 fixed, even though compute is 36 against 38.
- **narrow-N (16,8,2)** ([map](../../results/rtl/port_flip_narrow-N.svg)): at most
  1.02× (multicast, 15 of 30 cells). The reason is the same K = 8 depth. Unicast column split is
  1.83× *slower* (192 against 105 cycles), because it duplicates A and splits
  only two columns.

**Rule from the RTL.** A split pays off when K fits the split core
(K ≤ 4 here) and multicast removes the duplicated operand traffic. When K
exceeds the split core's rows, combined wins or ties. Changing that requires
hardware multi-K accumulation or cross-core K reduction.

## Study 2: sequence replay against the Python scheduler

Setup:

- **Sequences:**
  - mixed: aligned 16×8×8, narrow-N 16×8×2, short-K 16×2×8,
    tail 13×5×7, 8×4×8.
  - decode-like: M ∈ {1, 2}.
  - prefill-like: M = 24–32, with multiple rounds.
  - alternating: short-K and small-square shapes, which force mode changes.
- **Port settings (P, W):** (2, 8), (8, 8) and (1, 2).
- **Operand writes:** unicast and multicast.

Every policy runs as one RTL simulation with the same data and port rates,
and mode changes happen between jobs. The policies:

- `fixed`: the fixed 8×8 array.
- `always_combined`: the configurable design held in combined mode. It
  measured identical to fixed in every case.
- `always_four`: four-way split for every GEMM.
- `python_selected`: modes chosen by `systolic.fast_scheduler.optimal_plans_fast`
  over `systolic.fabric.Fabric` costs. The fabric is configured at RTL size:
  8×8, the same 128-word A buffer, I/O = P, 1-cycle switch, and no K
  sharding, which the RTL lacks. The RTL then executes the Python tile
  mapping.
- `python_modes_balanced`: the same modes with the balanced mapping.
- `rtl_oracle`: the same optimizer over RTL-measured per-GEMM costs for
  every (mode, mapping) pair. No executed policy beat it.

Data: [replay.csv](../../results/rtl/replay.csv).
Figures: [unicast](../../results/rtl/replay_unicast.svg), [multicast](../../results/rtl/replay_multicast.svg).

Speedup over fixed across the 12 sequence × port settings:

| Policy | Unicast geomean | wins / losses | worst | Multicast geomean | wins / losses | worst |
|---|---:|---:|---:|---:|---:|---:|
| always_four | 0.704× | 1 / 11 | 0.534× | 1.012× | 7 / 4 | 0.857× |
| python_selected | 1.043× | 11 / 1 | 0.859× | 1.081× | 10 / 2 | 0.908× |
| python_modes_balanced | 0.991× | 5 / 6 | 0.859× | 1.045× | 8 / 4 | 0.885× |
| rtl_oracle | **1.069×** | 12 / 0 | 1.012× | **1.116×** | 12 / 0 | 1.022× |

![replay](../../results/rtl/replay_multicast.svg)

**Findings**

- **Always-split is the wrong default.**
  - Without multicast it loses 11 of 12 settings.
  - With multicast it is roughly break-even overall.
  - It loses wherever K > 4, for example the prefill sequence at
    (1, 2) at 0.857×.
- **The oracle stays combined when combined is better.** In `mixed`
  with multicast at (2, 8), it picks C 4 4 C 4: combined for the aligned
  16×8×8 and the 13×5×7 tail, four-way for the narrow and short-K GEMMs.
  That gives 1.069×, against 1.020× for always-four.
- **The Python scheduler usually picks helpful modes.** It reaches
  1.043× (unicast) and 1.081× (multicast), about 60–70 % of the oracle's
  gain.
- **The Python scheduler fails where the output port binds.** It loses in
  3 of 24 settings: prefill-like at (1, 2) in both write modes (0.859× and
  0.955×), and mixed at (1, 2) with multicast (0.908×). The Python fabric
  model has two blind spots:
  - It charges egress for *final* outputs at the shared rate, but the RTL
    sends a partial output for every K tile.
  - It doesn't model the result sink's word rate.

  So it chose row split for every prefill GEMM. That produced 1,070
  output-stall cycles, against 446 for the oracle's C C C R.
- **The mapping matters as much as the mode.** The same Python modes run
  with the balanced mapping lose 6 of 12 unicast settings. The oracle mixes
  mappings per GEMM (shown as `b`/`p` in `replay.csv`).
- **Per-GEMM profiles compose.** A measured sequence total equals the sum of
  its isolated per-GEMM costs within 6 cycles. That 6-cycle difference is
  the 1-cycle switch charge, which the RTL hides under loading. So
  per-GEMM profiling is enough to schedule this prototype.
- **Absolute Python predictions are off by −19 % to +69 %.** For the fixed
  policy they are up to 59 % high: 668 against 451 RTL cycles for `mixed`
  at (2, 8). The Python model serializes egress after compute, while the
  RTL streams results during compute.

## What this means for the write-up

| Question | Answer from the RTL |
|---|---|
| Why did four-way lose 85 to 77? | Unicast operand duplication: 2× the source words outweighed 16 compute cycles saved. |
| Does multicast turn the kernel win into a full-job win? | Yes. On the fixture, the best multicast split beats fixed at every tested operand and result rate, by 1.04× to 1.84×. |
| When does fixed still win? | Unicast at operand links ≤ 2 words/cycle (≤ 4 for four-way). Any shape with K deeper than the split core. In those cases the configurable design should stay combined, and the oracle does. |
| Does a scheduler help across a workload? | An RTL-calibrated scheduler never lost: 1.069× unicast, 1.116× multicast geomean. The Python-model scheduler gets most of that gain but loses when the output port binds. |
| How much clock can the configurable design give up? | The break-even clock loss is 1 − 1/speedup. That is 22 % on the fixture at P = 2, W = 8 with multicast; 6.5 % and 10.4 % for the oracle's unicast and multicast geomeans; and 0 % wherever it falls back to combined. The ≈9 % replay threshold in the Python study falls in this range. Routed clocks for both designs (priority 3) decide it. |

## Limits

- **Simulation only.** These are cycle counts from RTL simulation. Without
  routed timing, nothing here measures a time or frequency gain.
- **Prototype scale.** The prototype is 8×8 with 4×4 blocks, and the
  sequences are small illustrative GEMMs, not traced layers.
- **The contract favours the fixed array:**
  - Loading is serial, with no double buffering.
  - Every K tile's partial outputs leave the fabric.
  - There is no cross-core K split.

  Removing these limits would cut the K > 4 penalties that currently favour
  combined.
- **Output ordering and the sink.** The sink accepts whole beats, and words
  within a beat are never reordered. A different output buffer could change
  how much the result rate W costs.
