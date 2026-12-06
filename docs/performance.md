# Planning latency and operand multicast

This follow-up improves the time it takes to choose and reuse a plan, and
tests the effect of sharing identical operands between concurrent cores.

## Changes and rationale

- The default exact sequence solver keeps only the cheapest plan per physical
  geometry at each GEMM. K-shard assignment affects local execution but
  adds no transition cost within a geometry. The solver therefore keeps at
  most four geometry states and compares staying against the best different
  state. When a sequence exactly repeats a block, it reuses the block
  transition and backpointers whenever the relative boundary scores repeat.
  The objective remains minimum cycles, then fewest physical mode changes.
- `PlanCache` returns a compiled, immutable plan for the same ordered shapes,
  starting geometry, and switch cost, under one fixed cost model. The decode
  experiment precomputes plans for upper-rounded context buckets and scores
  them using independently measured costs on the real context lengths.
- The optional multicast model counts identical A or B requests once at the
  shared interface per round. Identical requests must share the same source
  coordinates and the same K-shard extent. Core-edge word counts and PE compute
  stay unchanged. The shared-interface stage serializes inputs and outputs
  as before. This ideal delivery model assigns no additional multicast
  setup or routing cycles. It uses the same PE and buffer budgets as unicast.

Previous artifacts describe the original solver and unicast results. The
changes preserve the fixed register-level simulator and default unicast cycle
contract. Equal-scoring accelerated paths can choose a different tie than the
reference. The performance comparison checks both objectives and realized
cycles.

## Results

Local medians for prediction plus plan selection at 128 I/O words per cycle
and a 16-cycle transition. Cache timings look up an already compiled path.

| Workload | Reference | Fast | Cache hit |
|---|---:|---:|---:|
| ResNet-50, batch 1 | 16.70 ms | 12.51 ms | 0.028 ms |
| VGG-16, batch 1 | 8.23 ms | 7.02 ms | 0.013 ms |
| Decoder prefill | 43.90 ms | 5.87 ms | 0.148 ms |
| Decoder decode | 43.20 ms | 5.83 ms | 0.147 ms |

All paths above used the same measured execution cycles as their reference
paths. A shorter interleaved decode timing gave 9.22 ms for the reference and
1.15 ms for the fast solver. Absolute local timing depends on the benchmark
window. Both measured windows show a large planning improvement for the
repeated decoder trace.

The 11 sampled decode contexts span 224 through 288. Rounding up to buckets of
64 produced two cached schedule keys. The bucketed plans incurred the same
execution cycles as prediction at each exact context on all 11 samples. The
worst gap to exhaustive scheduling was 0.025%. This result covers the sampled
contexts, model, I/O rate, and transition cost.

At 32 shared I/O words per cycle and a 16-cycle transition, the ideal multicast
model produced the following changes. Each policy re-optimizes the plan for its
own delivery model.

| Workload | Unicast cycles | Multicast cycles | Cycles saved |
|---|---:|---:|---:|
| ResNet-50, batch 1 | 4,392,357 | 4,013,444 | 8.6% |
| VGG-16, batch 1 | 18,490,139 | 17,761,532 | 3.9% |
| Decoder prefill | 31,368,192 | 30,981,312 | 1.2% |
| Decoder decode | 6,831,376 | 6,774,928 | 0.8% |

For the new decoder trace, the predicted schedule saves 1,955,312 simulated
cycles relative to the fixed array. At an assumed 1 GHz clock this corresponds
to 1.96 ms of modeled GEMM time. Cache hits fit within that margin. A cold plan
fit in the shorter timing run. At the median of the longer timing run, it
needed three executions to pay back the initial planning cost.

## Reproduce

    python -m scripts.benchmarks.benchmark_performance
    python -m unittest -v scripts.checks.verify_performance scripts.checks.verify_generalization scripts.checks.verify_cnn_mapping scripts.checks.verify_scheduler scripts.checks.verify_fabric
    python -m scripts.checks.verify_model

Measure the multicast cost of each legal plan on one GEMM:

    python -m scripts.cli.simulate_fabric --m 256 --k 64 --n 128 --io-words-per-cycle 32 --multicast

Use the faster planner with the existing unicast predictor:

    python -m scripts.cli.schedule_model --phase decode --context 256 --hidden 1024 --heads 16 --feed-forward 4096 --policy optimal --io-words-per-cycle 128 --predictor results_cnn_mapping/cycle_predictor.json

Predicted CLI results label their cycle source. The saved predictor covers
unicast at the two trained I/O rates, 32 and 128 words per cycle, and a
reduction rate of 128 adds per cycle. Multicast schedules use measured costs.

[Planning latency](../results_performance/planning.csv),
[context buckets](../results_performance/buckets.csv),
[multicast comparison](../results_performance/multicast.csv), and the
[manifest](../results_performance/manifest.json) record the full results.
