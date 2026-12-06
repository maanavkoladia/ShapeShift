# Finer partitions and array scaling

This study tests three ways to extend the software scheduler. It adds finer
uniform partitions at the same PE count, lets both architectures tune their
wave length, and repeats an equal-PE comparison at a larger array size.

## Matched 128×128 experiment

The original topology offers four physical geometries and eight plans when K
allows every shard count. The 4×4 grid offers nine physical geometries and up
to 23 plans. Its five extra geometries use the same total 16,384 PEs.

| Row groups × column groups | Concurrent subarrays |
|---|---|
| 1 × 4 | Four 128×32 |
| 2 × 4 | Eight 64×32 |
| 4 × 1 | Four 32×128 |
| 4 × 2 | Eight 32×64 |
| 4 × 4 | Sixteen 32×32 |

The new modes use uniform tiles. All arms retain the existing maximum of four
K shards and use the same arithmetic, aggregate buffers, and memory rates.
They may choose among four matched memory policies with weight reuse,
double buffering, and optional multicast. A multicast split pays 16 cycles
per K step. Switches cost 16 or 128 cycles. The additional routing sensitivity
charges only the new geometries, per K step, and keeps the legacy modes
available as a fallback.

The workloads are all VGG-16 convolution and classifier GEMMs, a 256-token
decoder prefill, and a mixed four-sequence decode batch with contexts 63, 257,
1,023, and 2,049. Mixed decode batches the projections and keeps each
sequence's attention GEMMs independent. Backing/on-chip rates are 32/128
or 128/32 words per cycle with a 32-cycle backing service latency.

The backing-limited case also lets every arm choose the maximum feasible
wave length or half that length, rounded down with a minimum of one. This
choice applies after any buffer banking. The fixed array can choose either
wave length at each GEMM. The reported planning median times the sequence
solver on available costs. Candidate profile counts quantify how many
unique configurations it would have to measure to build those costs.

## Scaling experiment

The scale experiment tests an aligned GEMM `(256,256,256)`, a short stream
`(8,128,512)`, and a deep narrow GEMM `(1,1024,64)` on 128×128 and 256×256
fabrics. Fixed and adaptive arms are matched within each size. The 256×256
fabric has four times the PEs and logical storage. The external service
rates stay at 32 backing and 128 on-chip words per cycle. Compare the
relative adaptive improvement at each size under these stated resources.
This experiment uses the original four geometries and two matched memory
policies. No claim about a fabricated 256×256 design follows from it.

## Results at 128×128

At the backing-limited setting with a 16-cycle switch, the expanded menu
saved the following cycles. The original four physical geometries are the
legacy baseline for the middle comparison.

| Workload | Fine-grid cycles | Fewer cycles vs. legacy | Fewer cycles vs. fixed |
|---|---:|---:|---:|
| VGG-16, batch 1 | 17,878,534 | 2.64% | 17.82% |
| Decoder prefill | 31,359,760 | 0.27% | 15.56% |
| Mixed decode | 10,873,584 | 6.52% | 26.04% |

The on-chip-limited case gives nearly the same additional savings over
legacy. Under a 128-cycle switch, mixed decode still saves 6.18% over
legacy. It uses the 4×4 grid throughout that trace to avoid switching.
The 4×2 grid is the strongest single addition across the three workloads.
When it is the only added geometry, it saves 2.44%, 0.27%, and 6.10%,
respectively, in the reference backing-limited case. The full 4×4 grid
alone captures 6.52% on mixed decode.

At an extra 16 cycles per K step for any new geometry, the full menu's
backing-limited gains shrink to 1.66%, 0.19%, and 4.70%. At 64 extra
cycles, VGG-16 and prefill fall back to the legacy set. Mixed decode
retains 1.25% savings. The optional half-length wave did not improve
workload-level cycles for any arm or switch cost tested.

For mixed decode at the backing-limited reference setting, fine
partitioning increases the distinct plan-policy profiles from 384 to
1,104 and the median solver time from 5.20 to 12.62 ms with profiles
available. The execution savings are 758,656 cycles. At the project's
illustrative 1 GHz clock, that is 0.76 ms, which favors compiling and
caching the fine schedule for repeated use.

The artifact audit checked 8,280 profiles against the resource budget,
verified 54 nested comparisons and 180 routing-sensitivity cases, and
matched 1,152 overlapping legacy profiles against the saved memory study.
All 33 unit tests and seven fixed-model audit cases passed. The saved RTL
logs also passed their original 49 fixed and 77 configurable cases when
rechecked.

## Scaling results

| GEMM | 128×128 fixed → adaptive | Fewer cycles | 256×256 fixed → adaptive | Fewer cycles |
|---|---:|---:|---:|---:|
| Aligned (256,256,256) | 17,264 → 15,752 | 8.76% | 8,766 → 8,590 | 2.01% |
| Short stream (8,128,512) | 4,696 → 3,596 | 23.42% | 4,476 → 3,246 | 27.48% |
| Deep narrow (1,1024,64) | 4,106 → 3,228 | 21.38% | 4,106 → 3,196 | 22.16% |

The 256×256 array substantially improves the aligned GEMM even in fixed
mode. It barely changes the deep narrow case at this interface rate. The
relative value of partitioning depends on shape. The audit checked all 96
profiles for matched budgets within each size and recomputed each of the
12 one-GEMM comparisons directly from the profiles.

## Reproduce

    python -m scripts.benchmarks.benchmark_partitions
    python -m scripts.analysis.analyze_partitions
    python -m unittest -v scripts.checks.verify_partitions scripts.checks.verify_replay scripts.checks.verify_memory scripts.checks.verify_performance scripts.checks.verify_generalization scripts.checks.verify_cnn_mapping scripts.checks.verify_scheduler scripts.checks.verify_fabric
    python -m scripts.checks.verify_model

- [Fine-grid comparison](../results_partitions/fine_comparison.csv) includes
  wave tuning, mode choices, profile counts, and planning medians.
- [Geometry sensitivity](../results_partitions/geometry_sensitivity.csv)
  tests each added geometry independently and all five together. The
  legacy modes remain available in every arm.
- [Scaling comparison](../results_partitions/scale_comparison.csv) reports
  fixed and adaptive cycles within each size.

## Evidence for the report and presentation

| Claim | Evidence and scope |
|---|---|
| Shape determines where a fixed array loses capacity | The fixed-array sweeps isolate short M waves, shallow K tiles, and narrow N tiles. [Baseline analysis](../results_study128/analysis.md) |
| Adaptivity can improve cycle count after matching memory capabilities | Both architectures choose their memory policy per layer from the same menu. Cycle savings span 11.8%–29.5% across the reported cases. [Matched memory results](memory_experiments.md) |
| Caching resolves a practical planning bottleneck in the tested replay | Warm 64-token plans match the measured sequence oracle in the six stress cases. The cold mixed-decode comparison shows what happens when solving is on the request path. [Replay results](replay.md) |
| The neural planner and heuristic have different advantages | The heuristic matches or beats the MLP shortlist at equal profile budgets in the independent sweep. The frozen MLP alone chooses a near-optimal schedule with zero target profiles. [Generalization results](generalization.md) |
| A configurable RTL prototype works and operand delivery can erase kernel gains | The 64-PE prototype passes cycle-level output and mode-switch tests. The shared-port fixture shows four-way takes 85 total cycles against 77 fixed even though its enabled kernel is faster. [RTL results](../rtl/RESULTS.md) |

Claims about FPGA frequency, area, or physical elapsed time need
synthesis/place-and-route reports or board measurements. The RTL record
documents Verilator simulation and an unexecuted Vivado implementation flow.
The software evaluation and RTL simulation evidence are ready to use in the
report. Physical timing, multicast RTL, and hardware accumulation are
follow-up work. Keep simulated workload cycles, local host planning time,
and RTL cycle counts labeled separately in the report and slides.
