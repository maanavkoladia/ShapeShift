# Small language model and training GEMM evaluation

This final software check uses a published small-language-model configuration
and a separate example of the GEMMs involved in training. Both use the same
16,384 PEs, four memory-policy choices, 32 backing and 128 on-chip words per
cycle, and 16-cycle switch. Split multicast is charged 16 cycles per K step.
The fixed baseline can select a memory policy for each GEMM.

## Workloads

- **SmolLM2-135M.** The trace uses 30 layers, hidden size 576, intermediate
  width 1,536, nine query heads, three KV heads, and a 49,152-entry vocabulary.
  It assumes fused QKV and gate/up projections, dense rectangular attention
  GEMMs, and one next-token logits projection per request. Prefill consumes
  128 tokens and decode uses one query with a context of 128. The model
  configuration supplies dimensions. We simulate the derived GEMMs, with
  no weight download or model execution. Softmax, normalization, masking
  overhead, KV management, and framework fusion are outside the benchmark.
  [Published configuration](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/raw/main/config.json)
- **Training-shaped bottleneck.** A synthetic 14×14 convolution block lowers
  three forward operators to GEMMs and adds input- and weight-gradient GEMMs.
  For forward `(M,K,N)`, those gradients have shapes `(M,N,K)` and `(K,M,N)`.
  The dense case has 64 inner channels. The reduced case has 47 inner
  channels, using dense arithmetic on the remaining channels. Each
  comparison holds the shape fixed across architectures. No pruning
  algorithm, optimizer, gradient numerics, training epochs, or model
  accuracy is evaluated.

## Results

| Workload | Fixed cycles | Scheduled cycles | Fewer cycles |
|---|---:|---:|---:|
| SmolLM2-135M prefill | 15,773,340 | 13,361,648 | 15.29% |
| SmolLM2-135M decode | 7,655,010 | 6,635,482 | 13.32% |
| Dense bottleneck forward and backward | 68,072 | 57,662 | 15.29% |
| Reduced bottleneck forward and backward | 54,727 | 46,055 | 15.85% |

Prefill switches physical mode 62 times. Decode enters four-way mode once.
The solver takes 5.26 ms and 5.23 ms respectively on the profiled costs
in this run. These timings are host solve times and separate from the
simulated GEMM cycles. The run measured 864 profiles. Verification checked
the projection and attention dimensions, the gradient dimension transpose
rules, identical MAC counts across the three passes of each training
fixture, and the resource bounds of the measured profiles.

## Relationship to FlexSA

FlexSA and ShapeShift both change how systolic subarrays cooperate, and both
address the tradeoff between filling the PEs and retaining operand reuse.
FlexSA uses a per-wave compiler heuristic and explicit inter-core data paths
for pruned CNN training. Its evaluation uses mixed-precision GEMMs,
HBM2 and local/global buffer configurations, and an energy model. ShapeShift
evaluates a sequence-level, cycle-minimizing scheduler, including transition
cost and cached plans for inference. The RTL prototype tests functional
reconfiguration at 64 PEs in simulation. The small training experiment tests
the same shape mechanism on a bounded example. The results use different
workloads and memory models, so report each relative to its own baseline.
[FlexSA, sections VI–VIII](https://arxiv.org/html/2004.13027)

## Reproduce

    python -m scripts.benchmarks.benchmark_small_models

[Comparison](../results_small_models/comparison.csv),
[derived GEMM shapes](../results_small_models/workloads.csv), and
[plan profiles](../results_small_models/profiles.csv) record the run.
