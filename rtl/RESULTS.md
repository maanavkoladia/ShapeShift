# ShapeShift RTL prototype — results record

All numbers below come from **RTL simulation**. No synthesis or routed
results exist yet: this machine has only Vivado Lab 2024.2, under
`C:\Xilinx\Vitis\2024.2`, which cannot synthesize. The Vivado scripts are
written but have not been run. See [README.md](README.md) for the interface
and the commands.

## Environment

- Verilator 5.020 (Ubuntu 24.04 package, fetched with
  `rtl/scripts/fetch_tools.sh`), g++ 13.
- Python 3.12.3 standard library; `systolic/model.py` is unchanged.
- Command: `python3 rtl/run_regression.py`. Output goes to
  `rtl/build/<design>/results.json`.

## Test status

| Run | Fixed 8×8 | Configurable 64-PE |
|---|---|---|
| `verify_model.py` audit | PASS (7 configurations) | — |
| Default regression (seed 382, 40 random GEMMs; includes multicast and multi-round tiled cases) | PASS: 51 cases, 325 jobs, 115,656 MACs | PASS: 88 cases, 460 jobs, 127,422 MACs |
| `--random 300 --seed 2025 --skip-audit` | PASS: 311 cases, 2,347 jobs, 818,383 MACs | PASS: 348 cases, 2,745 jobs, 773,039 MACs |
| Performance study (`rtl/study/run_study.py`); every timed run is also checked | PASS: 132 cases, 213 jobs | PASS: 1,632 cases, 4,058 jobs |
| Simulation-only tag checker (`TAG_CHECK=1`) | no assertion | no assertion |
| Results transferred while `in_stall` blocked the step (default run) | 850 | 1,820 |

To check that the checker can fail, I injected ten bugs, one per run, plus
an unmutated baseline run. Each bug was detected:

- Ready ignored. Caught by the pending-result stability check.
- Row-split partial sums not restarted. Caught as value mismatches.
- LOAD one clock too long. Caught as clock mismatches.
- Mode accepted while busy. Caught as the next job's timing and phase
  differing from the model.
- Reversed weight order. Caught as value mismatches.
- Column-split activation mux removed. Caught by the tag-checker assertion.
- `out_taken` disabled. Caught as duplicate outputs.
- Wrong output coordinate. Caught as a missing or extra coordinate.
- Final flag forced on. Caught as final-flag and fixture mismatches.
- Multicast skips the second A bank. Caught as 60 value mismatches in the
  column-split and four-way multicast cases.
- Baseline with no injected bug. Passed.

## Operand-delivery study (summary)

The full report is [study/README.md](study/README.md). On the (8,4,8)
fixture with an operand link of 2 words/cycle and a result sink of 8
words/cycle:

| Variant | Total | Load | Compute | Output stall |
|---|---:|---:|---:|---:|
| fixed | 63 | 32 | 30 | 0 |
| four-way, unicast | 81 | 64 | 14 | 2 |
| four-way, multicast | **49** | 32 | 14 | 2 |

Each total also includes 1 accept cycle.

- **Why four-way lost.** Unicast four-way sends every operand twice, which
  costs more load cycles than the kernel saves.
- **Multicast reverses the result.** With multicast, the best split beats
  fixed at every tested operand rate (0.5–16 words/cycle) and result rate
  (1–16 words/cycle), by 1.04× to 1.84×.
- **Unicast only flips on a fast link.** Unicast four-way needs at least 8
  words/cycle of operand link.
- **Deep K still favours combined.** For K deeper than the split core's 4
  rows (aligned 16×8×8, narrow-N 16×8×2), splits gain at most 1.02×, and the
  configurable design stays combined.
- **Sequence replay.** An RTL-calibrated scheduler never lost to fixed:
  1.069× unicast and 1.116× multicast geomean over 12 settings. The Python
  scheduler reached 1.043× and 1.081×, but lost 3 of 24 settings where the
  result port bound.
- **Switching is hidden.** Mode changes cost 1 cycle and were fully hidden
  under operand loading in all 961 requests.

While running the study, I fixed one debug-only bug: `mac_fire` could
count a MAC on the first LOAD clock after a four-way job. PE state was never
affected.

## Kernel fixtures

Operands are ready, results are accepted every cycle, and there is no
overlap. Each value is the count of enabled clocks from the first weight
preload through acceptance of the last result. Every value equals the
Python model and the handoff.

| Workload | Mode | Per-core jobs `(m,k,n)` | Fixed | Config | Model / handoff |
|---|---|---|---:|---:|---:|
| (8,4,8) | combined | (8,4,8) | 30 | 30 | 30 |
| (8,4,8) | row | (4,4,8)×2 | — | 18 | 18 |
| (8,4,8) | column | (8,4,4)×2 | — | 26 | 26 |
| (8,4,8) | four-way | (4,4,4)×4 | — | 14 | 14 |
| (3,2,5) tail | combined | (3,2,5) | 22 | 22 | 22 |
| (5,3,7) tail | row | (3,3,7), (2,3,7) | — | 16 | 16 |
| (5,6,7) tail | column, N widths 4 and 3 | (5,6,4), (5,6,3) | — | 23 | 23 |
| (7,3,6) tail | four-way | (4,3,4), (4,3,2), (3,3,4), (3,3,2) | — | 14 | 14 |
| (3,9,5) multi-K, K tiles 8 + 1 | combined | (3,8,5), (3,1,5) | 44 | 44 | 44 |

- **(8,4,8) in all four modes.** The cores were run concurrently and the
  results assembled. Every mode gives exactly the same 8×8 C, with 256
  useful MACs and 64 final results. This holds for the deterministic,
  all-zero, and INT8-edge operand sets (−128, 127, −1, 0, 1, −127).
- **Combined (3,2,5).** 15 output coordinates, and the per-cycle MAC map
  equals the `simulate.py --detailed-trace` JSONL.
- **(3,9,5) multi-K.** 30 partial outputs and 15 finals. The concatenated
  per-tile MAC trace equals a single model run of (3,9,5) on 8×8. The
  testbench drives the K tiles and accumulates them; `res_final` marks the
  last tile.
- **Other multi-K cases.** Row (6,7,8), column (8,13,7), and four-way
  (5,6,7) also pass, using 34, 52, and 26 enabled clocks.
- **Overheads.**
  - Accepting a descriptor costs 1 cycle before LOAD starts.
  - Between K tiles, the testbench must also rewrite operands while the
    fabric is idle. There is no double buffering.

## Backpressure and input stalls

The result-ready signal was held low for 3 cycles at beat 2 and for 5 cycles
at the final beat. `in_stall` was held for 2 cycles during LOAD and 3 cycles
during EXEC. All runs had 0 duplicate or missing outputs, stable pending
data, and elapsed cycles equal to enabled clocks plus logged stall cycles.

| Mode | Enabled | Elapsed |
|---|---:|---:|
| combined | 30 | 43 |
| row | 18 | 28 |
| column | 26 | 39 |
| four-way | 14 | 24 |

The `overlap_stall_*` and random cases add random ready (≈62 % duty) and
input stalls. This makes the RTL transfer pending results while the input is
stalled, which exercises `out_taken`.

## Mode switch cost (configurable design, `mode_switch` case)

| Request | Old job in flight | Request → accept | Request → ready | Drain (request → last old output, inclusive) | Last old output → ready |
|---|---|---:|---:|---:|---:|
| combined → row | combined (8,4,8), 30 clocks | 29 | 30 | 29 | 2 |
| row → four-way | row (8,4,8) on core 0, 22 clocks | 21 | 22 | 21 | 2 |
| → column (idle) | none | 0 | 1 | — | — |
| → combined (idle) | none | 0 | 1 | — | — |

- **Drain dominates.** A switch is accepted on the first idle cycle after the
  old job's last result transfers. The new mode is ready one cycle later.
- **No other reconfiguration cost.** Weights reload and valid bits flush in
  every job's LOAD, so a switch adds nothing beyond the drain and 1 cycle.
- **Queued job.** The next job was presented while the request was pending.
  It was accepted exactly on the ready cycle, under the new geometry. Its
  per-cycle MAC map, lanes, and values all match the new mode's model.
- **Old outputs.** Every old output was received before the accept.

## Shared-port timing (same service rate for both designs)

Each run is one (8,4,8) GEMM. Both designs use the same operand ports, one A
word plus one B word per cycle, and result ready on every second cycle. The
counts run from the first operand write to acceptance of the last result. The
fixed and configurable designs give identical counts in combined mode.

| Design / mode | Operand write cycles | Kernel cycles (enabled + output stalls) | Total |
|---|---:|---:|---:|
| Fixed, combined | 32 | 44 (30 + 14) | 77 |
| Config, combined | 32 | 44 (30 + 14) | 77 |
| Config, row | 64 (B duplicated) | 28 (18 + 10) | 93 |
| Config, column | 64 (A duplicated) | 36 (26 + 10) | 101 |
| Config, four-way | 64 (A and B duplicated) | 20 (14 + 6) | 85 |

Each total also includes 1 descriptor-accept cycle.

**Reading the results.**

- **Kernel only.** On this fixture, four-way cuts enabled clocks from 30
  to 14, a 2.14× reduction. The configurable design could lose up to about
  53 % of its clock frequency before the fixed array wins.
- **With operand loading.** Once the same ports must load operands, the
  split modes are *slower* than combined at an equal clock. Without
  multicast, operands are duplicated across cores. Shared-operand
  multicast is therefore the first optional item to build.
- **Scope.** These are prototype-size results under this interface. They do
  not describe the 128×128 fabric.

## Synthesis / implementation status

**Not run.** `rtl/vivado/build.tcl` and `sweep.py` take the part and the
clock period as inputs. They run identical out-of-context flows for both
designs and write the reports the handoff requires. Because no Vivado
synthesis install is available, no timing, area, or critical-path numbers
are claimed. The scripts have not been executed, so expect small fixes on
the first run.

Lint status:

- Slang elaboration is clean for `ss_synth_top`, `tb_ss`, and both tops.
  The only notes are unused alternate-top definitions.
- Verilator `-Wall` shows only two kinds of warning, both intentional:
  - `UNUSED*`: the unused south outputs of the bottom blocks, and the tag
    ports when `TAG_CHECK=0`.
  - `PINCONNECTEMPTY`: the synthesis harness leaves the debug outputs
    `step_o`, `phase_o`, and `dbg_mac_fire` unconnected.

From the structure, I expect these timing-critical paths. Vivado must
confirm them:

- **Stall fan-out.** The shared step enable goes from the bottom-row
  partial-sum valid bits, through `out_ok` (OR of 16 lanes plus
  `res_ready`), to the clock enable of every PE register. This path
  exists in both designs; it is slightly wider in the configurable one.
- **MAC path.** The path from the injection register through the multiply
  and add into `p_q` is the same in both designs. In split modes, the
  row-4 partial-sum mux adds one 2:1 mux on the row 3 → 4 path.
- **Result outputs.** Results leave the bottom-row MAC combinationally
  (`res_data = p_nx`). This is required to match the model's
  `m+2R+n-2` acceptance timing. The harness registers it.

## Outstanding work

1. Run `rtl/vivado/sweep.py` on a part with a full Vivado install. Record
   the following for both designs: WNS/WHS, unconstrained paths,
   LUT/FF/DSP/BRAM, the fastest period that meets timing, and the
   critical-path class.
2. Accumulate multi-K results in hardware, using an output buffer that sets
   the final flag. The testbench currently does the accumulation. The study
   shows this matters: the partial outputs sent for every K tile, plus the
   extra descriptors, are why split modes do not win when K exceeds the
   split core's 4 rows.
3. ~~Shared-operand multicast~~ — done as multicast storage writes; see
   study/README.md. Delivery from one source to several cores where a
   consumer can stall is not exercised, because storage writes never stall.
4. Double-buffered operand storage, so the next tile can load while the
   current one runs (overlap). The current storage requires the fabric to
   be idle during writes.
5. Optional work: cross-core K split with reduction, and a board wrapper
   with counters or ILA for mode request, ready, job accept, backpressure,
   and final output (the `perf_*` counters exist already).
6. Hardware legality checks on descriptor extents. These are currently the
   host plan's responsibility.
