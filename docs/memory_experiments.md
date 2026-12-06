# Matched memory experiments

This study gives both the fixed 128×128 and partitionable 128×128 fabrics the
same memory capabilities, then measures how much of the partitioning benefit
survives. It uses the full ResNet-50 and VGG-16 GEMM traces at batch one and
the larger illustrative decoder in prefill and one-token decode.

## Memory model

Backing memory traffic and shared on-chip delivery have separate rates. The
three scenarios use 32/128, 128/32, or 128/128 words per cycle, in backing/on-chip
order. Each nonempty backing-memory read or output-write batch pays a 32-cycle
latency. Words are logical operand or accumulator elements. The model includes
no DRAM banks, burst coalescing, or chip-specific latency calibration.

All comparisons use 16,384 PEs, 16,384 A-buffer words, 16,384 output-accumulation
words, a 16,384-word B staging bank, and a reserved 16,384-word B cache.
K shards and disjoint output tiles run in lockstep K steps within a round.
Each step uses the fixed register-level simulator's measured wave timing.
Output writes and K reductions serialize at the end of each round.

- **Cold** stages inputs and runs computation serially. The reserved B cache
  remains unused.
- **Reuse** uses a word-bounded shared LRU B cache and retains the current B
  slice in a PE's weight registers when exactly the same slice follows.
  Cache hits save backing reads. Register hits also avoid on-chip delivery
  and the original wave preload. Cache and register residency reset between
  GEMMs.
- **Double buffering** partitions the original A capacity into two banks.
  This can shorten the M wave. The next K step of a round can stage A after
  the previous preload, when the B staging bank is free. Output accumulation
  stays in place. No prefetch crosses output rounds.
- **Multicast** counts an identical A or B slice once across concurrent cores
  in the same step. Shared delivery and backing reads are charged independently.
  The main sweep assumes zero extra distribution latency. The penalty sweep
  provides a charged case.

This timing contract differs from the first fabric model's whole-round
ideal-service timing. Compare fixed and split schedules under the same
memory configuration. The study also selects the best tested policy separately
for fixed and scheduled modes, both once per workload and separately per GEMM.
The per-GEMM variant allows either architecture to choose a memory policy free
of transition cost at layer boundaries. Physical geometry transitions still cost
16 cycles.
All arms use the same fixed N-major round assignment, no convolution-specific
input gathering or reuse, and identical backing-memory latency.

## Results

Allowing both the fixed and adaptive architectures to choose the best tested
memory policy separately for every GEMM gives the following reductions in
total cycles versus fixed.

| Workload | Backing limited 32/128 | On-chip limited 128/32 | Wide 128/128 |
|---|---:|---:|---:|
| ResNet-50, batch 1 | 16.6% | 17.1% | 24.9% |
| VGG-16, batch 1 | 16.8% | 16.8% | 27.9% |
| Decoder prefill | 17.0% | 17.1% | 29.5% |
| Decoder decode | 11.8% | 11.8% | 21.2% |

Under the backing-limited setting with serial reuse on both architectures,
scheduling saves 6.4% of ResNet-50 cycles, 8.7% of VGG-16 cycles, 0.6% of prefill
cycles, and 18.8% of decode cycles. This comparison keeps the buffering and
delivery policy fixed.

Double buffering on the fixed decoder reduces decode from 10.36 million to
8.20 million cycles in the backing-limited setting. The same change increases
fixed prefill from 37.14 million to 46.38 million cycles when both use weight
reuse. Halving the A-bank capacity shortens the combined array's wave and
drives more weight fetches. The partitioned prefill schedule can use a split
that keeps longer waves and overlaps input service.

With a 16-cycle multicast tax per split K step, the backing-limited,
double-buffered reuse schedule still saves another 5.6% of ResNet-50 cycles,
3.6% of VGG-16 cycles, and 5.4% of prefill cycles versus unicast. Decode falls
back to unicast at that penalty. These are sensitivity results for the assumed
rates and stage timing.

The run produced 6,480 plan profiles and 288 matched schedule comparisons.
All 25 unit tests and seven fixed-model audit cases passed. An independent
artifact audit checked resource bounds, useful work, input and output
conservation, service-cycle accounting, and the tuned-policy bounds.

## Reproduce and inspect

    python -m scripts.benchmarks.benchmark_memory
    python -m scripts.analysis.analyze_memory
    python -m unittest -v scripts.checks.verify_memory scripts.checks.verify_performance scripts.checks.verify_generalization scripts.checks.verify_cnn_mapping scripts.checks.verify_scheduler scripts.checks.verify_fabric
    python -m scripts.checks.verify_model

- [Matched comparisons](../results/memory/comparison.csv) report cycles,
  compute, waits, output service, backing and on-chip words, reuse, and overlap.
- [Per-plan profiles](../results/memory/profiles.csv) and
  [manifest](../results/memory/manifest.json) record resource use and sources.
- [Tuned comparisons](../results/memory/tuned_comparison.csv) let each
  architecture choose its best tested memory policy.
- [Layer-tuned comparisons](../results/memory/layer_tuned_comparison.csv) allow
  both architectures to choose the policy per GEMM and report those choices.
- [Multicast penalty sweep](../results/memory/multicast_penalty.csv) adds
  0–64 cycles to every split K step on the multicast path, including steps
  without duplicates. Each GEMM can fall back to the same unicast geometry.
