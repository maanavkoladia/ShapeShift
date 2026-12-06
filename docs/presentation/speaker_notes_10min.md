# ShapeShift — 10-minute speaker notes

Nine slides, 600 seconds total. All slide text is black; blue and teal are diagram accents.

## 1. ShapeShift: make one array fit more workloads
**Timing: 0:00–0:45 (45 seconds)**

Our goal is to get more useful work from the same compute resources. We start with a 128 by 128 systolic array and investigate whether it should operate as one large array or as smaller cooperating or independent cores. A systolic array is a grid of processing elements that multiply and accumulate as data moves through it. Different matrix shapes may benefit from different operating modes. Today we are presenting the fixed-array measurements that guide that design. We have not yet measured a speedup from partitioning. The images are schematic: every proposed mode preserves 16,384 MAC processing elements.

Sources: Original proposal, slides 5–8; docs/architecture.md

## 2. One fixed shape leaves hardware idle
**Timing: 0:45–1:45 (60 seconds)**

Matrix multiplication is the main computation we study. A fixed array cannot adapt its dimensions to every input. In this schematic, the left workload uses all columns, while the right workload uses only a few. The outlined cells still exist, but do no useful multiplication. There is also a time cost: loading weights and filling and draining the array take clocks even when the matrix fits spatially. Our utilization metric counts useful multiply-accumulates divided by all physical processing elements times total cycles. The picture illustrates spatial occupancy only; it is not a measured utilization percentage. This motivates adapting the effective array shape, but we first need to identify the actual sources of waste.

Sources: docs/architecture.md; original proposal, slide 3

## 3. We are in Phase 1: measure before we redesign
**Timing: 1:45–2:45 (60 seconds)**

This follows the original proposal. Phase 1 characterizes the fixed baseline. We have built a cycle-by-cycle Python model and collected shape sweeps, traces and utilization results. The original study focused on a 64 by 64 array; the expanded study centers on 128 by 128. The current collection is complete for the defined experiments, and we are now interpreting the findings. Phase 2 is the shape-adaptive design and mapper. After that, we compare the modes fairly using the same workloads and resources. The diagram is a project roadmap, not a claim that the architecture is already implemented. The immediate purpose of Phase 1 is to tell us which cases deserve attention in Phase 2.

Sources: Original proposal, slides 5–8; results/study128/analysis.md

## 4. We tested thousands of matrix shapes
**Timing: 2:45–4:00 (75 seconds)**

The 128 by 128 baseline contains 66,628 unique matrix shapes. That includes every M and N combination from 1 through 256 at K equal to 128, plus aligned, skinny, wide and irregular cases and illustrative neural-network layer dimensions. We also compare 107 common shapes across 18 configurations: different array sizes, aspect ratios and wave lengths. Each distinct wave is simulated clock by clock and its measured counters can be reused when the exact same independent wave repeats. Direct runs check that this composition is correct. The saved validation report passes. These workloads are a controlled experiment, not a traced production workload mix. We use them to isolate causes rather than claim an average real-world speedup.

Sources: results/study128/analysis.md §1; validation/validation_report.json

## 5. Even a perfect fit spends most capacity on overhead
**Timing: 4:00–5:30 (90 seconds)**

Consider an aligned matrix multiplication with M, K and N all 128 on a 128 by 128 array. Every physical row and column participates, yet overall utilization is only 25.1 percent. The measured run takes 510 clocks. About 25.1 percent of its PE-cycle capacity is idle during weight loading, and 49.8 percent is idle during execution fill and drain. The remaining 25.1 percent is useful multiplication. The two bar segments show useful versus all non-useful capacity, not a sequence of wall-clock phases. This is a result of our serial-loading model and the 128-row wave limit, not a universal ceiling for real accelerators. It tells us that fixing spatial mismatch alone is insufficient: we must consider temporal overhead too.

Sources: results/study128/csv/gemm_128x128_w128.csv: M=K=N=128; docs/architecture.md

## 6. One extra row can cause a sharp utilization drop
**Timing: 5:30–6:45 (75 seconds)**

Here we change only M, the number of input rows streamed over time. K and N both stay at 128. With M equal to 128, all work fits into one M wave and the measured time is 510 cycles. Increasing M to 129 adds a second wave containing just one row. That second wave still pays loading and pipeline costs, increasing total time to 893 cycles. Utilization drops from 25.10 to 14.45 percent for less than one percent additional useful work. There are related effects at K and N tile boundaries, with different spatial mechanisms. We focus on this single example because it makes the problem visible. These tail cases are important tests for a future partitioning strategy; we have not yet shown that splitting fixes them.

Sources: results/study128/csv/gemm_128x128_w128.csv: (128,128,128), (129,128,128)

## 7. Longer waves help—but need larger buffers
**Timing: 6:45–8:00 (75 seconds)**

A wave is a group of input rows streamed through the array before the next reload. Longer waves amortize fixed overhead when M is large enough. For the illustrative projection with dimensions 2048 by 4096 by 4096, increasing the wave limit from 128 to 1024 reduces measured total cycles from 8.36 million to 2.88 million. However, the required A-input and output buffer capacities each grow by eight times, from 16,384 to 131,072 words. For M equal to 1 or 32 at the same K and N, longer waves do not help once the whole M dimension already fits. This is why we should not assume that simply adding buffering solves every low-utilization case. The comparison is a fixed-array result, not a reconfiguration result.

Sources: results/study128/analysis.md §4; CSVs 128x128_w128 and 128x128_w1024

## 8. Next: choose a mode that fits the workload
**Timing: 8:00–9:15 (75 seconds)**

The proposed architecture has four 64 by 64 building blocks. They could operate together as a 128 by 128 array, as two medium arrays, or as four smaller cores. The two-way picture shows a row split into two 64 by 128 arrays; a column split into two 128 by 64 arrays is also a candidate. Phase 1 motivates trying smaller effective dimensions for short streams and poorly filled tiles, while retaining a combined mode. However, a single smaller array can have higher utilization and still take longer because it has fewer processing elements. Therefore the four cores must be evaluated concurrently at the whole-fabric level. Routing, operand delivery and any partial-sum reduction have costs. These operating modes are proposed, not implemented or measured.

Sources: Original proposal, slide 6; results/study128/analysis.md §§5–6

## 9. Success means less time with the same resources
**Timing: 9:15–10:00 (45 seconds)**

Our next steps are to implement the split modes, map work across the cores and compare against the fixed baseline. We will keep the total PE budget and aggregate buffers equal, state bandwidth assumptions and include switching, routing and reduction costs. We will check correctness as well as total completion time and report regressions alongside wins. Whole-fabric utilization includes every idle core. The current simulator assumes ideal local operand availability, so its array-boundary word counters are not DRAM traffic. The key conclusion from Phase 1 is that low utilization has identifiable causes. Phase 2 tests whether adaptive modes can reduce the resulting execution time without hidden extra resources.

Sources: Original proposal, slides 7–8; docs/architecture.md; proposed Phase 2 evaluation
