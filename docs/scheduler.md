# Offline scheduling for a known model

The scheduler chooses PE partitions for an ordered list of GEMMs. It minimizes
the total simulated cycles, including physical mode changes between layers.
It uses the same 16,384-PE fabric, buffer budgets, and measured core timing as
the [single-GEMM evaluation](fabric.md).

## Run the scheduler

    python -m scripts.checks.verify_scheduler -v
    python -m scripts.benchmarks.benchmark_scheduler
    python -m scripts.cli.schedule_model --phase prefill --context 128 --io-words-per-cycle 128
    python -m scripts.cli.schedule_model --phase decode --context 128 --io-words-per-cycle 128 --policy optimal --steps
    python -m scripts.cli.schedule_model --workload layers.json --io-words-per-cycle 128 --switch-cycles 16

For a known model, supply a JSON array with the actual execution order and GEMM
dimensions. Repeating an entry schedules another GEMM and reuses its profile.

    [
      {"name": "projection", "m": 128, "k": 768, "n": 2304},
      {"name": "attention_scores_head_1", "m": 128, "k": 64, "n": 128}
    ]

The built-in decoder illustration has 12 blocks, a hidden size of 768, 12
attention heads of width 64, and a feed-forward width of 3,072. Each block
includes fused QKV, two GEMMs per head, an attention output projection, and
two feed-forward projections. Prefill has 128 query tokens. Decode has one
query token and 128 key/value positions. Heads execute sequentially in the
workload, so the measured opportunity is partitioning each GEMM.

## Design and rationale

| Decision | Rationale |
|---|---|
| Profile each distinct GEMM once per I/O setting | Repeated layers reuse measured plan costs. The profiler disables the single-GEMM switch charge, so the sequence adds it exactly where needed. |
| Track physical geometry between GEMMs | A change between combined, row split, column split, and four-way split pays a transition. Changing the K-shard assignment within a geometry has zero transition cost in this model. |
| Optimize the sequence with dynamic programming | For each GEMM and possible ending plan, keep the cheapest prefix. Future cost depends on the current geometry, so a costlier prefix ending in the same plan cannot improve the final result. Break cycle ties by fewer mode changes. |
| Compare with transition-aware greedy | Greedy minimizes this layer's execution plus immediate switching cost. Any further gain from the optimizer comes from using the known future layers. Static baselines keep combined or four-way geometry. |

Each schedule starts combined unless another initial mode is supplied. An
initial change is charged, and the schedule ends in its last mode. There is
no terminal reset charge. The implementation is optimal for the supplied
linear GEMM sequence, legal plan costs, and constant transition penalty.
The [optimized solver](performance.md) tracks physical geometries and reuses
identical transitions across repeated blocks. The original per-plan solver
remains available for equivalence and latency comparisons.

The workload sums GEMM completion cycles. Softmax, normalization, nonlinear
operations, KV-cache traffic, inter-layer operand residency, and parallel
execution across GEMMs are outside the benchmark. The switching cost and
shared bandwidth are sensitivity inputs for a simulated fabric.

## Benchmark results

At 128 shared I/O words per cycle and a 16-cycle switching cost, each workload
contains 336 GEMMs.

| Workload | Fixed cycles | Always-split cycles | Greedy cycles | Optimal cycles | Optimal speedup vs. fixed |
|---|---:|---:|---:|---:|---:|
| Prefill | 4,265,280 | 5,581,744 | 4,238,208 | 4,238,016 | 1.006× |
| One-token decode | 2,774,952 | 1,766,248 | 1,738,888 | 1,738,888 | 1.596× |

For prefill, lookahead lowers the number of physical switches from 36 to 24 at
the same execution cost. At a 128-cycle penalty, the savings over greedy grow to
24,576 cycles. At a 2,048-cycle penalty, the optimal prefill schedule stays
combined. At 32 shared I/O words per cycle, combined mode wins for prefill
throughout the tested switching range.

For decode, the optimal and greedy policies both enter the four-way geometry
once and keep it throughout the workload. They choose between independent
output tiles and a two-way K split within that geometry. At 32 I/O words per
cycle and a 16-cycle penalty, the decode schedule still reaches 1.267× the
fixed-array speed for these GEMMs.

## Verification and artifacts

- [Scheduler tests](../scripts/checks/verify_scheduler.py) compare with exhaustive search on
  80 short sequences and cover lookahead, changing K plans without switching
  geometry, profile reuse, cycle accounting, and workload dimensions.
- [Comparison](../results_scheduler/comparison.csv) covers four policies,
  two workloads, three shared I/O scenarios, and five switch costs.
- [Reference schedules](../results_scheduler/reference_schedules.csv) give
  the full per-layer traces at 128 I/O words per cycle and a 16-cycle switch.
- [Plan profiles](../results_scheduler/profiles.csv) and the
  [run manifest](../results_scheduler/manifest.json) record the cost table and
  reproducibility inputs.

The benchmark completed in 23.02 seconds and saved 288 plan profiles, 120
comparisons, and 2,688 reference trace rows. All five scheduler tests, five
fabric tests, and seven fixed-model audit cases passed. A separate check
reconciled the trace steps with the profiles, compared policy totals, and
verified the source hashes.
