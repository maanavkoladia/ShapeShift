# Frozen predictor evaluation on new workloads

This experiment tests the trained 16-unit MLP on VGG-16 and a larger decoder
configuration. It loads the [saved predictor](../results/cnn_mapping/cycle_predictor.json)
without updating its weights. The benchmark records its hash and any exact
GEMM shapes that overlap the earlier training data.

## Evaluation method

- **VGG-16** uses configuration D, batch one, and a 224×224 RGB input.
  Its trace contains all 13 convolution and three classifier GEMMs.
  [VGG architecture](https://arxiv.org/abs/1409.1556)
- **Illustrative decoder** uses 12 blocks, hidden size 1,024, 16 heads,
  feed-forward width 4,096, and context 256. It runs prefill with 256 queries
  and decode with one query. Both traces contain 432 GEMMs.
- **Equal profiling budget** gives the MLP its two highest-ranked plans plus
  combined mode, with duplicates removed. The heuristic gets exactly the same
  number of plans for every shape and also includes combined mode. It ranks
  candidates by padded tile rounds, estimated operand volume, and K-shard
  reduction work. These estimates only rank candidates. The existing
  register-level simulator measures execution costs for all reported schedules.
- **Timing** measures exhaustive profiling and both shortlists separately with
  empty wave caches at 128 shared I/O words per cycle and a 16-cycle transition.
  Each timing includes the schedule solve. Measured shortlist cycles are checked
  against the exhaustive cost table.

The evaluation covers simulated GEMM completion, including modeled I/O and
partition transitions. Pooling, nonlinear operators, convolution-specific
activation reuse, and decoder KV-cache traffic are outside the model.

## Results

At a 16-cycle transition cost, exhaustive scheduling reduced simulated GEMM
cycles relative to the fixed 128×128 array as follows.

| Workload | Cycles saved at 128 I/O words/cycle | Cycles saved at 32 I/O words/cycle |
|---|---:|---:|
| VGG-16 | 17.7% | 7.6% |
| Decoder prefill | 1.3% | 0.0% |
| Decoder decode | 38.8% | 22.0% |

[Execution savings figure](../results/generalization/execution_savings.png)

At 128 shared I/O words per cycle and a 16-cycle transition, the cold planning
times and measured schedule gaps were:

| Workload | Profiles, exhaustive → shortlist | Exhaustive time | MLP time | Heuristic time | MLP extra cycles | Heuristic extra cycles |
|---|---:|---:|---:|---:|---:|---:|
| VGG-16 | 96 → 29 | 31.3 s | 28.7 s | 28.1 s | 0.004% | 0.004% |
| Decoder prefill | 48 → 14 | 17.3 s | 11.9 s | 12.0 s | 0.000% | 0.000% |
| Decoder decode | 48 → 18 | 8.9 s | 5.1 s | 5.3 s | 0.025% | 0.000% |

[Profiling tradeoff figure](../results/generalization/profiling_tradeoff.png)

The heuristic tied the MLP shortlist in 20 of 30 bandwidth and switch
scenarios and produced fewer cycles in the other 10. Both shortlists stayed
within 0.025% of the exhaustive schedule across this sweep. With zero target
profiling, the MLP's worst gap was 0.461%. The number of skipped profiles
overstates the wall-time savings on VGG-16 because the plans reuse many of the
same measured waves. The timings are single local runs.

The MLP was frozen throughout evaluation. Neither new decoder trace contains a
training shape. One VGG-16 classifier GEMM, `(1,4096,4096)`, appeared in training.
The other 11 distinct VGG-16 shapes were unseen. All 16 unit tests and seven
fixed-model audit cases passed. A separate artifact check verified the equal
budgets, exhaustive ordering, and frozen model and source hashes.

## Reproduce

    python -m scripts.benchmarks.benchmark_generalization
    powershell -File scripts/analysis/plot_generalization.ps1
    python -m unittest -v scripts.checks.verify_generalization scripts.checks.verify_cnn_mapping scripts.checks.verify_scheduler scripts.checks.verify_fabric
    python -m scripts.checks.verify_model

[Comparison CSV](../results/generalization/comparison.csv) contains the
bandwidth and switching-cost sweep. The [cold timings](../results/generalization/timings.csv),
[per-plan profiles](../results/generalization/profiles.csv), and
[manifest](../results/generalization/manifest.json) record the underlying
measurements and frozen-model provenance.
