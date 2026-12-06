# ShapeShift Phase 1 presentation — speaker notes

Editable presentation: `../../ShapeShift_Phase1_Progress.pptx`

## 1. Improving Systolic Array Utilization

The project goal is to partition a 128 by 128 array into cooperating or independent subarrays while preserving 16,384 total MAC PEs. Current evidence comes only from fixed arrays. The reconfigurable architecture and its mapper are the next phase. Authors retained from the original proposal.

Sources: Original proposal, slides 5–8; results/study128/analysis.md

## 2. We are in Phase 1: characterize the fixed baseline

The original Phase 1 proposed 8/16/32/64 array characterization and heatmaps. Completed work includes a 64x64 study and an expanded 128x128 baseline, with 16 through 256 square sizes, wave lengths, and equal-PE rectangles. The current dataset is synthetic and illustrative rather than extracted framework traces. Phase 2 has not been implemented. Phase 1 collection is complete for the present study, while design interpretation continues.

Sources: Original proposal, slides 5–8; repository contents

## 3. What the simulator actually measures

This is a register-level Python model, not RTL or measured FPGA hardware. Activations move right and partial sums move down one registered hop per clock. Each wave loads weights, then executes and drains; waves do not overlap. The same token operations support shape-only and exact-integer numerical modes. Overall utilization includes all physical PEs and all preload and execution clocks.

Sources: systolic/model.py; docs/architecture.md

## 4. A validated dataset for explaining shape sensitivity

The original 64x64 study covers 50,071 unique GEMMs. The 128x128 baseline contains 66,628 unique GEMMs, including the exhaustive 65,536-point M,N grid at K=128. A 107-shape subset is evaluated on all 18 configurations, producing 68,447 GEMM-configuration rows. Exact measured-wave memoization is checked against direct simulation. Saved validation status is PASS; it has not been rerun for this presentation. DNN and LLM dimensions are illustrative, not traced production kernels.

Sources: results/baseline64/analysis.md; results/study128/validation/validation_report.json

## 5. Utilization drops at wave and tile boundaries

The heatmap is the existing measured artifact, not an interpolated reconstruction. K=128 fills all physical rows, so this grid cannot establish K-row underutilization. It isolates M stream effects and N column effects. The full baseline has mean utilization 11.490% and capacity-weighted utilization 23.033%. Those depend on the chosen workload mix and are not production estimates.

Sources: results/study128/plots/heatmap_mn_util_cycles_128x128_K128.png; analysis.md §2

## 6. Even a perfectly aligned GEMM reaches only 25.1%

For (128,128,128), the measured counters are 510 total cycles, 128 preload cycles, 382 execution cycles and 2,097,152 useful MACs. The capacity components are normalized by 16,384 times 510 PE-cycles. Fill/drain here is idle capacity during execution, not a separate serial block of wall-clock time. There are no unused rows or columns in this example. The 25.1% is conditional on this fixed serial-loading model and w=128, not a universal systolic-array limit.

Sources: results/study128/csv/gemm_128x128_w128.csv: M=K=N=128

## 7. One extra element can trigger a nearly empty tile

Each row changes one dimension from 128 to 129 while the other two remain at 128. M adds a one-row wave; K adds a one-deep K tile whose sums must still drain through all physical rows; N adds a one-column tile. These distinct mechanisms motivate dimension-specific candidate modes, but do not establish a scheduler threshold or prove speedup from splitting.

Sources: results/study128/csv/gemm_128x128_w128.csv; analysis.md §3

## 8. Longer waves help large M, but not small batches

For the large projection (2048,4096,4096), longer waves reduce repeated preload/fill/drain. Buffer words per A-input and output buffer equal w times 128. The M=1 and M=32 projections with K=N=4096 are unchanged once wave_rows>=128 because each already fits into a single M wave. Buffer capacities are logical word requirements, not SRAM area estimates. No benefit from partitioning has yet been measured.

Sources: results/study128 CSVs for 128x128_w128/256/512/1024; analysis.md §4

## 9. Smaller arrays are busier—but can take more cycles

Values are computed directly from the common 107-shape subset, avoiding the much larger baseline grid. Weighted utilization is summed MACs divided by summed capacity. Sum of cycles is dominated by large workloads. A single 64x64 array has one quarter the PEs of a 128x128 array; this is not a comparison of four concurrent 64x64 cores. Under fixed buffers the 256x256 result is 85.85M cycles, still below the 128x128 result of 108.26M; the README sentence calling it slower than the baseline is inconsistent with its own table and is not used here.

Sources: results/study128/csv: comparison subset, 107 identical shapes, fixed wave_rows=128

## 10. The preferred shape changes with the buffer policy

These are three monolithic fixed arrays with 16,384 PEs each, not physically demonstrated modes of the proposed 128x128 fabric. Fixed wave_rows=128 requires different A/output buffer sizes: 8192/32768, 16384/16384, 32768/8192. Fixed-buffer budgets allow at most 16384 words per buffer, producing wave_rows 64/128/64. Sole wins are over 107 common shapes; ties are shown separately. Aspect-ratio results motivate a resource-aware experiment, not a claim of reconfiguration speedup.

Sources: results/study128/analysis.md §6; derived/equal_pe_winners.csv

## 11. One 128×128 fabric, several operating modes

The conceptual building block is four 64x64 cores, preserving 16,384 MAC PEs. Candidate modes are one 128x128, two 64x128, two 128x64, and four 64x64. Each needs explicit configurable boundaries, operand routing, output handling and control. A horizontal cut through K changes partial-sum paths; independent K partitions require a reduction. The equal-PE 64x256 and 256x64 experiments are not assumed realizable by simply cutting a square fabric. No interconnect implementation, synthesis or measured split-mode speedup is claimed.

Sources: Original proposal, slide 6; proposed 128×128 organization

## 12. Match the mapping strategy to the measured loss

These are candidates to evaluate, not learned rules or demonstrated thresholds. Partitioning M or N assigns disjoint output rows or columns, so outputs need no cross-core reduction, although operands may be replicated or broadcast. Partitioning K splits the reduction dimension and needs partial-sum merging. Any gain requires enough independent work to occupy cores and adequate input/output service. A split with only one busy core can look efficient locally while wasting total-chip capacity.

Sources: Measured evidence: analysis.md §§2–6; mapping strategies are proposed hypotheses

## 13. Measure speedup at the whole-fabric level

The original proposal starts with maximizing utilization. At fixed total PE count, fixed useful MAC count and a common wall-clock interval, maximizing whole-fabric utilization is equivalent to minimizing cycles. This equivalence does not hold if utilization excludes idle cores, overhead, or uses different PE budgets. Use an oracle that enumerates legal modes as a reference, then develop a simple mapper and test on held-out shapes. Baselines should include the original combined array and always-split organization. Count multicast/replication, switching, stalls and reduction in modeled completion. DRAM traffic requires a memory model and cannot be inferred from existing array-boundary counters.

Sources: Original proposal, slides 7–8; proposed Phase 2 evaluation contract

## 14. Turn Phase 1 evidence into a testable architecture

No calendar dates are invented. The next deliverables are: a precise mode/routing/buffer contract; a separate multi-core model preserving the fixed model and its frozen artifacts; correctness and timing verification; mode enumeration and a simple cost-aware mapper; and matched-resource evaluation. Real traced GEMMs and RTL/synthesis are useful extensions, but are not claimed as completed work or guaranteed deliverables. Success means reductions in completion time on targeted cases without hidden resource increases, and explicit reporting of regressions.

Sources: Original proposal, slides 6–8; proposed implementation sequence

## 15. What these results establish—and what remains open

All numerical results come from saved local experiment artifacts. No new benchmark sweep was run. The original proposal uses schematic 100/50/25 percent occupancy illustrations; those are not the temporal utilization metric used here. The simulator has no memory latency, SRAM conflicts, weight-load overlap or numerical overflow model. The 128x128 baseline mean is 11.490%, capacity-weighted 23.033%; the common 107-shape subset has 23.444% capacity-weighted utilization. Different workload sets must not be mixed. Source hashes bind the caches to the fixed simulator; this presentation does not modify those files.

Sources: docs/architecture.md; docs/verification.txt; results/study128/validation/validation_report.json
