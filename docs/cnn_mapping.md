# ResNet-50 scheduling and learned mapping

This experiment measures ShapeShift on every convolution and the final
classifier of ResNet-50 v1.5, then tests whether a small neural predictor can
reduce profiling while retaining a good schedule.

## Workload and fixed-resource comparison

The input is 224×224, with batches of one and eight. The ordered trace follows
TorchVision's 3/4/6/3 bottleneck stages, downsampling in the 3×3 convolution,
and executes each projection shortcut after its residual branch. The trace
contains 53 convolutions, including the four projection shortcuts, and one
classifier GEMM. There are 21 distinct shapes per batch and 4,089,184,256 dense
MACs for one image. [TorchVision architecture](https://docs.pytorch.org/vision/main/models/generated/torchvision.models.resnet50.html)

A convolution maps to a GEMM with `M = batch × output height × output width`,
`K = input channels × filter height × filter width`, and `N = output channels`.
ShapeShift measures GEMM cycles and operand service at the fabric boundary.
Convolution-specific activation reuse and address generation, pooling,
normalization, nonlinear operations, shortcut addition, and scheduling
parallelism across branches are outside the modeled workload.
[Convolution GEMM dimensions](https://docs.nvidia.com/deeplearning/performance/dl-performance-convolutional/#implicit-gemm-dimensions)

The scenarios use 16,384 PEs, 16,384 A-input words, and 16,384 output words.
The experiment changes shared I/O and the cost per physical mode transition.
At a 16-cycle switch cost:

| Batch | I/O words per cycle | Fixed cycles | Always-split cycles | Optimal cycles | Cycle reduction |
|---:|---:|---:|---:|---:|---:|
| 1 | 128 | 2,322,474 | 2,395,554 | 2,027,469 | 12.7% |
| 8 | 128 | 15,301,327 | 17,092,351 | 14,107,691 | 7.8% |
| 1 | 32 | 4,554,752 | 5,964,738 | 4,392,357 | 3.6% |
| 8 | 32 | 30,708,474 | 43,561,850 | 30,480,858 | 0.7% |

Greedy tied the optimal scheduler in all four rows. At batch one, 32 words
per cycle and a 2,048-cycle switch penalty, lookahead saved another 1,936 cycles.

## Learned cost model

The predictor is a one-hidden-layer MLP with 16 ReLU units. It learns the log
of measured cycles relative to ideal MAC work. Features describe tile
occupancy, work distribution, operand volume, reduction volume, and the plan
geometry. Its 584 training examples come from the earlier generic shape and
Transformer experiments. Any GEMM shape present in either CNN batch is excluded
from training. The previously saved profiles use the same fabric budgets and
reduction rate. Legacy per-GEMM switching charges are removed from the labels.

The predictor is evaluated in two ways. The prediction-only policy gives the
predicted costs to the sequence scheduler. The shortlist policy measures its
top two predicted plans and combined mode, then runs the same sequence solver
on measured shortlist costs. An existing nearest-neighbor mapper provides a
second zero-profiling comparator. Every schedule's execution cycles are scored
using the exhaustive ResNet cost table, including transitions. The shortlist
also runs a separate cold-cache measurement at batch one and 128 I/O words
per cycle to check wall-clock profiling time.

## Learned-mapping results

At a 16-cycle switch cost, extra cycles are measured against the optimal
schedule from exhaustive profiles.

| Batch | I/O words per cycle | Nearest-neighbor excess | MLP-only excess | MLP shortlist excess | Shortlist profiles |
|---:|---:|---:|---:|---:|---:|
| 1 | 128 | 6.214% | 0.971% | 0.659% | 52 / 168 |
| 8 | 128 | 4.941% | 0.0006% | 4 cycles | 48 / 168 |
| 1 | 32 | 2.675% | 0.557% | 0.0037% | 50 / 168 |
| 8 | 32 | 4 cycles | 0.620% | 4 cycles | 46 / 168 |

For batch one and 128 words per cycle, the shortlist reduces the number of
plan profiles by 69% and cold profiling time from 47.67 to 29.18 seconds.
The wall-clock reduction is 39% because different plans share cached PE waves.
The prediction-only schedule uses the existing training data and needs zero
target-model profiles to choose plans. Exhaustive target profiles are still
used to score it independently in this experiment.

All three CNN and learned-mapping tests, five scheduler tests, five fabric
tests, and seven fixed-model audit cases passed.

## Reproduce and inspect

    python -m scripts.benchmarks.benchmark_cnn
    python -m scripts.benchmarks.benchmark_learned
    python -m unittest -v scripts.checks.verify_cnn_mapping scripts.checks.verify_scheduler scripts.checks.verify_fabric
    python -m scripts.checks.verify_model

- [CNN comparisons](../results/cnn_mapping/cnn_comparison.csv) and
  [reference schedules](../results/cnn_mapping/cnn_schedules.csv) contain
  four policies across the batch, I/O, and switch settings.
- [Learned comparisons](../results/cnn_mapping/learned_comparison.csv) and
  [prediction accuracy](../results/cnn_mapping/learned_accuracy.csv) report
  cycle regret and profiling coverage.
- [CNN manifest](../results/cnn_mapping/cnn_manifest.json) and
  [learned manifest](../results/cnn_mapping/learned_manifest.json) record
  counts, timing, configuration, and source provenance.
