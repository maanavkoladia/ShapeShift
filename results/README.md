# ShapeShift experiment results

| Directory | Saved measurements |
| --- | --- |
| [baseline64](baseline64/) | Fixed 64×64 baseline sweep, wave cache, validation, and figures |
| [study128](study128/) | Fixed-array shape, wave-length, and buffer sweeps centered on the 128×128 baseline |
| [fabric](fabric/) | Configurable fabric and mapping comparisons |
| [scheduler](scheduler/) | Scheduling policies, per-plan profiles, and reference schedules |
| [cnn_mapping](cnn_mapping/) | CNN workload schedules, learned-cost comparisons, and the saved predictor |
| [generalization](generalization/) | Held-out workloads, predictor timing, and profiling tradeoffs |
| [memory](memory/) | Matched memory-policy comparisons and multicast sensitivity |
| [partitions](partitions/) | Partition geometry, granularity, and array scaling |
| [performance](performance/) | Planning latency, context buckets, and multicast comparisons |
| [replay](replay/) | Software request traces and scheduling replay |
| [small_models](small_models/) | GEMM shapes and scheduler performance for small models |
| [next_steps](next_steps/) | RTL estimator validation, hardware extensions, and planning overhead |
| [rtl](rtl/) | RTL operand-port sweep, sequence replay, and plots. See the [study methodology](../rtl/study/README.md). |

Saved manifests and logs retain the paths and source hashes recorded when their experiments ran. For current commands, see the [scripts guide](../scripts/README.md) and the [fixed-array study guide](../experiments/README.md).
