# Final software and hardware-extension experiments

This follow-up tests four proposed improvements: a result-port-aware scheduler,
planning selected by its amortization cost, hardware K-tile accumulation, and
overlapped operand loading. All changes are outside `rtl/` so the chip agent can
continue its work independently. The original register simulator is unchanged.

## Evidence and reproduction

Run from the repository root:

```text
python -B -m scripts.benchmarks.benchmark_next_steps
python -B -m scripts.analysis.analyze_next_steps --verify
python -B -m scripts.cli.schedule_prototype --gemm 8 4 8 --gemm 3 9 5 --multicast --operand-rate 2 --result-rate 8
```

The first command preserves snapshots of the existing RTL measurements and
frozen predictor under `results/next_steps/inputs/`. Later runs reuse those
snapshots rather than following concurrent RTL edits. Use a new `--output`
directory to evaluate a newer set of RTL measurements. The input profile JSON
comes from `rtl/build/study/profile_config/results.json`; it must exist for a
first run. Checked-in experiment snapshots make the existing run reproducible
without a new Verilator build.

Start with [the generated results](../results/next_steps/analysis.md).
[The manifest](../results/next_steps/manifest.json) records source hashes,
input hashes, budgets, and experiment sizes. [The audit](../results/next_steps/summary.json)
checks those hashes, cycle accounting, oracle bounds, and all 192 new large-array
profiles against the earlier independently saved generalization study.
[Regression output](../results/next_steps/verification.txt) records 41 passing
unit tests and seven original-model audit cases.

## Result-port-aware scheduling

`systolic/rtl_cost.py` models the 64-PE prototype independently of its RTL:
physical K/N geometry, both tested tile mappings, restricted operand multicast,
one accept cycle per K-tile job, weight preload, per-clock result beats, and the
16-word token-bucket sink. Every K tile emits partial results under the original
contract. Input and output links have separate service rates. Multicast shares
identical operand coordinates, never merely equal numeric values.

The estimator matches all 960 saved port-sweep cases and all 672 saved per-GEMM
replay profiles exactly. It uses no fitted parameters or target cycle labels.
These are validations against existing simulations, not newly run RTL tests or
a claim that unseen designs must match. Additional independent tests compare
output beats against the unchanged register simulator and output stalls against
a clock-by-clock sink implementation.

Schedules chosen with estimated costs match the measured-profile oracle in all
24 replay settings. Measured per-GEMM costs are composed with a conservative
one-cycle mode-switch charge. Actual RTL switches in the earlier study overlap
loading, so these totals are not the earlier directly simulated sequence totals.
Fixed is allowed to choose either tested output mapping at each GEMM. Under this
comparison the estimator-selected schedules achieve 1.059x unicast and 1.109x
multicast geometric-mean speedup over fixed, winning all 24 cases.

`scripts/cli/schedule_prototype.py` exposes the estimator and scheduler without requiring a
profile table. Its optional hardware-extension flags describe proposals and must
not be interpreted as capabilities of the current RTL.

## Accumulation and overlapped loading

The design-space sweep has seven workload families, five operand/result-rate
pairs, and unicast/multicast delivery: 70 cases per design variant. Workloads
include the four earlier miniature RTL sequences, deep-K and uneven-tail
sequences, and 32 seeded random shapes. These are prototype-scale GEMMs, not
executions of complete neural networks.

All arms reserve 64 PEs, 128 INT8 activation words, 128 INT8 weight-staging words,
and 256 INT32 output words: 1,280 bytes excluding PE registers and control. The
original RTL has only 64 weight-staging words and no local multi-K accumulator;
the new reservation is explicitly charged to *both* fixed and configurable
architectures. These storage reservations describe the modeled extensions, not
the current 192-byte RTL operand store.

Double buffering splits the same 128 activation words into two banks, halving
per-bank wave capacity. Two 64-word weight banks are reserved. Loading the next
tile can overlap the current job; first load and final completion remain exposed.
No cross-GEMM overlap, weight retention, or free extra activation capacity is
assumed. Output mappings and physical modes are reoptimized for each variant.

Two accumulation organizations are tested:

- **Drain afterward.** Receive all partial results into local storage, then
  serialize final results after the K tiles complete. This reduces external
  traffic but adds a drain phase.
- **Forward final sums.** Accumulate intermediate K tiles locally, then combine
  and forward the final tile's results as they arrive. A beat waits until both
  accumulator service and the result sink can accept it. This avoids a separate
  final drain. It assumes a same-cycle read/add/forward path that needs RTL timing
  validation.

Across the 70 cases, drain-afterward accumulation achieves only 0.974x the
original adaptive design's performance and regresses in 49 cases. Double
buffering alone achieves 1.079x and regresses in 17 cases. Final-sum forwarding
alone achieves 1.074x, improving 33 cases and tying 37. Forwarding plus double
buffering achieves 1.138x, improving 57 cases and regressing in 13. Its worst
ratio is 0.867x, so double buffering should not be forced indiscriminately.

With forwarding and double buffering given to both architectures, adaptivity
achieves 1.220x geometric-mean speedup over the matched fixed design. This is a
different comparison from the 1.138x improvement over the old adaptive design.

Accumulator sensitivity tests use 16, 4, or 1 words/cycle, paired with 0, 1, or 4
additional cycles per tile. They expose dependence on accumulator throughput and
latency; these are combined sensitivity settings, not an isolated sweep of each
factor. No SRAM bank-conflict, area, power, or routed critical-path model is
included. Numeric tests independently assemble K-tile outputs and compare with
direct integer GEMM, but do not validate a proposed accumulator RTL implementation.

## Planning overhead and caching

This experiment uses the separate 128x128 unicast contract supported by the
existing frozen neural predictor. It does not reuse the small prototype's cycle
numbers or claim to model full transformer/CNN execution. Workloads are the
existing VGG-16 GEMM list and illustrative 12-block decoder prefill/decode lists.

`systolic/budget_planner.py` provides:

- A switch-aware greedy heuristic that memoizes repeated shape/mode decisions.
- An immutable `PreparedRequest` that hashes and deduplicates known layer shapes
  once. Warm requests reuse this signature; rebuilding it is cold work.
- A bounded plan cache keyed by the request, reuse expectation, incoming geometry,
  and switch cost, with one immutable hardware/predictor contract per planner.
- An experimental gate that pays for NN prediction or full profiling only when
  an estimated remaining improvement can amortize its setup cost.

The gate uses a 5% heuristic uncertainty allowance, independent inference-timing
calibration, and a fixed 60-second profiling budget. It never reads target cycle
labels before deciding to profile. The uncertainty allowance is not a proven
bound. Cheap heuristic planning can beat this gate when the gate adds overhead
or pays for a neural prediction that does not improve the schedule.

All cold planning policies are charged for request-signature preparation. Full
register-model profiling is actually rerun once per workload from an empty wave
cache. Its measured cost is then charged to every scenario that uses it; the
scenario totals are accounting replays, not repeated thousands of physical runs.
Planning latency uses 31 local samples after three warmup rounds, with policies
interleaved in a seeded shuffled order to reduce host timing drift. Median, p95,
and raw samples are saved. Fixed receives zero
planning overhead. Exact-precompiled has offline profiling explicitly excluded
from request time and recorded separately.

The study reports 1, 10, 100, 10,000, and 100,000 repeated uses at assumed 100 MHz
and 1 GHz. Both clock settings are conversions, not measured device frequencies.
Total time adds measured CPU planning and modeled GEMM execution. Host/device
dispatch and other neural-network operations remain outside the model.

The useful deployment pattern remains prepared requests and cached plans. In the
final interleaved measurements, rebuilding a raw-shape signature costs
0.476-0.491 ms on decoder traces. Reusing the prepared signature costs
0.0052-0.0066 ms. That distinction matters because the modeled prefill cycle
saving is only 0.196 ms at 1 GHz.

For the illustrative decode sequence at that assumed clock, fixed GEMM time is
5.040 ms. Including cold planning, the cheap heuristic takes 4.465 ms and the
budgeted planner takes 4.496 ms. Cold NN planning takes 9.009 ms and loses. An
already compiled exact schedule including its cache lookup takes 3.090 ms;
building its cost table requires 8.16 seconds of offline profiling. Prefill still
loses with cold planning and gains only about 1.3% with a prepared exact schedule.
The NN does not improve on the heuristic enough to justify its extra cost on
these three workloads. This does not establish that it will fail on other shapes.

The full timing table is in the generated analysis. Local host timings vary, so
use its measurements rather than combining timings from different experiment runs.

## Work log and rationale

1. Read the chip agent's saved port and sequence studies and identified partial
   result traffic and whole-beat sink backpressure as missing scheduler costs.
2. Implemented an independent estimator rather than fitting the saved cycle
   labels. Checked every saved profile and exposed a runnable scheduling CLI.
3. Modeled equal-budget accumulation and double buffering. Preserved negative
   results instead of reporting only favorable shape/port combinations.
4. Added final-sum forwarding after the serial final drain proved costly. Tested
   slower accumulation service to expose how implementation costs could erase gains.
5. Measured profiling, heuristic, neural, and cached scheduling. Replaced repeated
   shape hashing with prepared signatures and memoized greedy decisions.
6. Added numerical tiling, sink, budget, cache, and greedy-reference tests. Audited
   frozen inputs, original-model integrity, cycle totals, and historical profiles.

The RTL agent should prioritize result-port-aware mode selection, local K-tile
accumulation with final-sum forwarding, and an optional operand-prefetch path.
The next hardware evidence needed is an implementation of those contracts with
functional regression, followed by matched synthesis/place-and-route timing and
area. None of these software results substitutes for that physical validation.
