# Partitionable fabric design and work log

ShapeShift evaluates a 128×128 compute fabric built from four 64×64 blocks. The
experiment asks when changing the grouping reduces completion time under the same
compute and buffer budgets. The [fixed-array simulator](../systolic/model.py)
provides the core wave timing for both phases.

## Run the model and benchmark

    python -m scripts.checks.verify_model
    python -m scripts.checks.verify_fabric -v
    python -m scripts.benchmarks.benchmark_fabric
    python -m scripts.cli.simulate_fabric --m 256 --k 64 --n 128 --plan all
    python -m scripts.cli.simulate_fabric --m 256 --k 64 --n 128 --plan best --io-words-per-cycle 128 --switch-cycles 16
    python -m scripts.cli.simulate_fabric --m 256 --k 64 --n 128 --plan mapped --io-words-per-cycle 128 --switch-cycles 16

The standard-library scripts require Python 3.10 or newer. Use
`python -m scripts.benchmarks.benchmark_fabric --output PATH` to save a separate run. The CLI reads mapper
calibration from `results/fabric` by default. Pass `--calibration PATH` to use a
different run with matching fabric settings.

## Work completed and rationale

| Work | Design decision |
|---|---|
| Fabric geometries | Model one 128×128 array, two 64×128 arrays, two 128×64 arrays, or four 64×64 arrays. Each geometry accounts for all 16,384 PEs. |
| Buffer allocation | Share 16,384 A-input words and 16,384 output-accumulation words equally among active-mode cores. Per-core wave limits are 128 in combined mode and 64 in the three split modes. |
| Concurrent output tiles | Give each core disjoint output tiles in N-major, then M order. A round completes when its slowest core completes. Idle cores and time waiting at the barrier count against whole-fabric utilization. |
| Optional K shards | Assign two or four cores to one output tile when the geometry and K allow it. Split K into balanced contiguous ranges, then merge exact integer partial sums. |
| Single-mode mapping | Select a geometry and K split once per GEMM. Use the relative measured cycles of up to three nearby calibration shapes. The distance uses log-scaled dimensions and tile-tail fractions. |
| Evaluation | Compare fixed combined mode, always four independent cores, the calibration-based mapper, and the fastest enumerated plan. Calibration uses 12 shapes. The 15 held-out shapes include boundary, irregular, small-K, narrow-N, and illustrative projection cases. |

## Timing and resource assumptions

Core compute time comes from the existing register-level simulator. Numeric
runs execute each core job directly. Shape-only runs memoize identical serial
waves within a process. The fabric runs output tiles in rounds with a barrier
before the next round. Each core tile serially accumulates its own K waves under
the fixed-array timing contract.

With a finite shared I/O rate, each round pays separately for ingress and
completed-output egress, rounded to full cycles. Ingress charges every A or B
word delivered at any core boundary, including duplicated operands and repeated
loads. This models a shared service cost with no multicast credit and no
overlap credit. The surcharge represents servicing waves over the round and
implies no extra capacity to hold the entire round's incoming data at once.
Core preload and injection still consume their usual cycles.
The optional [multicast evaluation](performance.md) credits identical source
slices shared within a round while preserving the core-edge counters.

K sharding reserves an output tile in each participating core. Each additional
shard costs one cross-core add per output element. A separate shared reducer
charges cycles at its configured adds-per-cycle rate. That rate assumes enough
local partial-sum transport to feed the reducer. A noncombined plan also pays
one configurable switch latency per independent GEMM, starting from combined
mode. The [offline scheduler](scheduler.md) carries the physical mode between
GEMMs and charges transitions for the whole sequence.

The finite I/O and reduction rates and switch latency are sensitivity inputs.
DRAM service, bank conflicts, physical routing and timing, precision-specific
arithmetic, area, and energy are outside this model.
The enumerated best uses this implementation's legal plans and round schedule.

Effective throughput is useful MACs divided by fabric completion cycles.
Multiplying by an assumed clock in Hz gives an estimated MAC rate for this
model. [Published TPU specifications](https://docs.cloud.google.com/tpu/docs/performance-guide#tensor_dimensions)
give architectural context. They describe hardware with its own dataflow,
arithmetic, compiler, and memory system. [FlexSA](https://arxiv.org/abs/2004.13027)
is the architectural reference for flexible subarrays.

## Benchmark findings

The run produced 848 plan measurements and 60 held-out comparisons in 153.14
seconds on the local simulator. The aggregate speedups divide total combined
cycles by total strategy cycles. The largest projection dominates these totals,
so the win and regression counts show how each strategy behaves across shapes.

| Shared I/O | Switch cycles | Reduction adds per cycle | Always split | Mapper | Enumerated best | Mapper wins / regressions |
|---|---:|---:|---:|---:|---:|---:|
| Ideal | 0 | 128 | 1.027× | 1.027× | 1.028× | 12 / 3 |
| 128 words/cycle | 16 | 128 | 0.769× | 1.015× | 1.015× | 7 / 0 |
| 32 words/cycle | 16 | 128 | 0.614× | 1.005× | 1.007× | 2 / 0 |
| 128 words/cycle | 16 | 16 | 0.769× | 1.015× | 1.015× | 4 / 1 |

At 128 I/O words per cycle and 128 reduction adds per cycle:

| GEMM (M, K, N) | Combined cycles | Best cycles | Best plan |
|---|---:|---:|---|
| (256, 64, 128) | 1,532 | 1,292 | Two 64×128 cores or four 64×64 cores |
| (256, 256, 256) | 6,640 | 6,640 | Combined |
| (32, 1024, 64) | 3,584 | 1,736 | Four 64×64 cores sharing the K reduction |
| (1, 4096, 4096) | 524,320 | 328,752 | Four independent 64×64 cores |
| (2048, 4096, 4096) | 12,615,680 | 12,615,680 | Combined |

The first split case leaves 240 cycles of headroom before the split ties
combined mode. Each of the three 128-to-129 single-axis tails favors combined
mode in this scenario. The mapper picked a plan tied for best on 10 of 15
shapes and missed some profitable splits, including the best K shard count on
the deep-reduction case. In the ideal-I/O scenario its worst regression was
1.323× the combined cycle count.

## Verification and benchmark artifacts

- [Model tests](../scripts/checks/verify_fabric.py) check rectangular and small arrays, all legal
  modes, tails and partially filled rounds, exact output assembly, parallel timing,
  resource limits, and mapping behavior.
- [Summary](../results/fabric/summary.json) records benchmark settings, source
  hashes, numeric verification at full fabric size, and aggregate results.
- [Per-case comparison](../results/fabric/comparison.csv) records fixed,
  always-split, mapper, and best-plan cycles. Positive split slack is the extra
  cycle budget the fastest split has before tying combined mode.
- [All measurements](../results/fabric/all_plans.csv) include the calibration
  rows and the compute, service, switch, and reduction counters for each plan.

All seven fixed-model audit cases and all five fabric tests passed. The first
full-size benchmark GEMM produced the same numeric output in all eight legal
plans. A post-run check verified cycle accounting, MAC and output conservation,
and buffer and PE budgets on all 848 rows. All 16 overlapping combined-mode
cases matched the saved 128×128 fixed baseline on cycles, MACs, A and B words,
partial outputs, and final outputs.
