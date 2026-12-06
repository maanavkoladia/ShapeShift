# Serving replay under memory stress

This study carries the physical PE mode between consecutive requests and
tests whether cached schedules retain their measured cycle advantage.

## Workloads and comparison

- **Long prompt.** One prefill request with 1,024 tokens followed by eight
  single-token decode requests at context lengths 1,025 through 1,032.
- **Mixed decode.** Four successive batches, each with four independent
  sequences. The first contexts are 63, 257, 1,023, and 2,049. All four
  contexts grow by one per request. Projections batch the queries. Attention
  runs separate score and value GEMMs per head and sequence, preserving
  each context length.

Both workloads use the illustrative 12-block decoder with hidden size
1,024, 16 heads, and feed-forward width 4,096. Memory scenarios use backing
and on-chip rates of 32/128, 128/32, or 16/64 words per cycle. The first
two charge 32 cycles of backing latency per issued batch. The last charges
96. Every architecture has the same 16,384 PEs, A buffer, output buffer,
weight staging, weight cache, and six tested memory policies. Changes in
physical geometry cost 16 cycles.

The fixed baseline can choose a memory policy for each GEMM and is credited
with zero request-path planning time. Greedy and request-exact use the
actual dimensions. The sequence oracle can see the whole replay. Bucketed
plans round each decode context up to a multiple of 32, 64, or 128. Their
cache key includes the starting geometry. Every reused plan keeps the
chosen memory policy and is scored with measured costs for the actual
GEMM dimensions.

The benchmark records profiling separately from request-path plan lookup
and solving. Cold cache timing starts with the measured costs available
and no cached paths. Warm timing is the median of seven replays with the
compiled paths available. To illustrate the scale of the two contributions,
the report adds local CPU planning time to simulated GEMM time at an
assumed 1 GHz. These sums exclude runtime I/O and host dispatch, pooling or
nonlinear kernels, softmax, KV-cache updates and placement, and any overlap
between requests. The model counts attention operands as GEMM transfers.
The reported first request is the modeled GEMM sequence for that request.

## Results

The 64-token cache matched the sequence oracle's GEMM cycles on all six
workload and memory combinations. The 32-token cache also matched all six.
The worst 128-token bucket gap was 0.00083%. Each tested width had two
representative request signatures per workload. The 64-token runs
compiled three entries because the initial geometry is part of the key.

| Memory case | Workload | Fixed replay | Cold 64-token cache | Warm 64-token cache | GEMM cycles saved |
|---|---|---:|---:|---:|---:|
| Backing limited | Long prompt | 253.36 ms | 223.00 ms | 211.27 ms | 16.6% |
| Backing limited | Mixed decode | 59.07 ms | 100.86 ms | 46.21 ms | 21.9% |
| On-chip limited | Long prompt | 253.36 ms | 234.13 ms | 211.27 ms | 16.6% |
| On-chip limited | Mixed decode | 59.07 ms | 121.32 ms | 46.21 ms | 21.9% |
| High latency | Long prompt | 447.79 ms | 427.82 ms | 406.77 ms | 9.2% |
| High latency | Mixed decode | 103.77 ms | 158.62 ms | 88.49 ms | 14.8% |

The times combine measured host planning with GEMM cycles converted at the
assumed clock. Offline profiling is separate. In the high-latency long prompt
case, the estimated first prefill request moves from 306.14 ms fixed to
278.79 ms warm. Mean subsequent decode request time moves from 17.71 ms to
16.00 ms. Mixed decode has less work per request to amortize a cold compile.
At the same high latency, its first request is 25.86 ms fixed, 45.68 ms cold,
and 22.06 ms warm.

Greedy and per-request exact matched the sequence oracle's modeled execution
cycles on all six comparisons. Their live solving time was higher than warm
cache lookup, and per-request planning erased the mixed-decode savings in
these host timings. The 64-token bucket reduced the number of plan-policy
profiles needed from 1,248 to 576 for the long prompt and from 1,680 to 720
for mixed decode. The offline benchmark measured the union of shapes used
by all policies, so those counts do not imply a particular offline
wall-clock speedup.

The replay covers 10,224 GEMMs per memory scenario, 60 policy comparisons,
and 11,376 profiled plan/policy/shape combinations in total. All 28 unit
tests and seven model audit cases passed. The artifact audit checked mode
continuity, cache hits, cycle and planning totals, oracle bounds, and source
hashes across all 390 request rows.

## What RTL could verify

A small RTL prototype would establish implementation costs that the
simulator treats as parameters. Four small tiles with combined and split
modes can exercise configurable boundaries, state draining on a mode change,
and shared delivery under backpressure. Score the outputs and cycle traces
against the Python model, then synthesize fixed and configurable versions
with equal PE and storage budgets on the same device and timing constraints.

Record the measured switch latency, multicast latency, resource usage, and
maximum clock. The cycle advantage translates to lower accelerator execution
time only if the adaptive-to-fixed clock ratio exceeds the adaptive-to-fixed
cycle ratio. In the high-latency long prompt replay, that ratio is 0.908 for
GEMM execution, so a clock loss of roughly 9% could erase the cycle gain.
A small prototype can test the control and routing assumptions.
Its frequency and area should be reported at the prototype's array size.

## Reproduce

    python -m scripts.benchmarks.benchmark_replay
    python -m unittest -v scripts.checks.verify_replay scripts.checks.verify_memory scripts.checks.verify_performance scripts.checks.verify_generalization scripts.checks.verify_cnn_mapping scripts.checks.verify_scheduler scripts.checks.verify_fabric
    python -m scripts.checks.verify_model

[Comparison](../results/replay/comparison.csv) reports cycle and planning
totals for each replay. [Request trace](../results/replay/requests.csv) records
the actual and representative contexts and the physical mode at each
boundary. [Profiling](../results/replay/profiling.csv) records the measured
profile corpus, and the [manifest](../results/replay/manifest.json) records
the configuration and source hashes.
