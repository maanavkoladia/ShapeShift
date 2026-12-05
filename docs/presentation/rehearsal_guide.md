# ShapeShift: slide-by-slide rehearsal guide

This is an explanation of the presentation, not a word-for-word speaking script. Use it to understand the evidence, decide what to point at, and practice explaining the results in your own words. The full deck is 12 slides with a 10-minute timing target. The title and reminder are intentionally brief so that most of the time remains available for the experiments.

The central argument is: **workloads stress different parts of an array; our fixed-array experiments identify those losses; the next phase tests whether adaptive, concurrent subarrays can reduce completion time under the same resource budget.**

A few terms to keep consistent:

- **GEMM:** matrix multiplication, A[M,K] × B[K,N] = C[M,N].
- **M:** rows of A streamed through the array over time. In projection examples it can represent token or batch rows; in the convolution examples it represents output positions under the chosen im2col mapping.
- **K:** reduction dimension, mapped to physical array rows in this model.
- **N:** output width, mapped to physical array columns.
- **PE:** processing element performing multiply-accumulate operations.
- **Wave:** one execution unit with a bounded group of M rows and one K/N tile; it preloads weights, executes, then drains.
- **Utilization:** useful MACs divided by all physical PEs × total cycles. It includes loading, idle PEs and pipeline overhead.
- **Buffer budget:** storage capacity in words, not measured SRAM area or bandwidth. Input words and output accumulator words need not have the same bit width.

## 1. ShapeShift

**Timing: 0:00–0:20 — 20 seconds.**

**Purpose.** Reestablish the project name, class and team: ShapeShift, ECE 382N, Group 17; Ibraheem Moin, Maanov Koladia and Mazen Hassouna. This is the results update after the original proposal.

**How to use the visual.** The four-block image recalls the eventual subarray idea. It is a conceptual illustration, not completed hardware. Introduce the team and identify this as the Phase 1 update; save technical details for the following slides.

**What the audience should retain.** This presentation reports what the team has learned since proposing a shape-adaptive systolic array.

**Connection to the next slide.** Give a short reminder of the project question before discussing the experiments.

## 2. Project reminder: observe first, then adapt

**Timing: 0:20–0:55 — 35 seconds.**

**Purpose.** Separate the overall goal from the current milestone. The goal is to improve useful work and reduce completion cycles with the same total number of MAC PEs. Right now, the team is observing when fixed arrays waste capacity and why.

**Explain the two columns.** Phase 1 varies matrix dimensions, physical array dimensions and buffering. Those controlled experiments reveal whether poor utilization comes from empty rows/columns, short streams, or repeated loading and pipeline overhead. Phase 2 will use that information to choose combined, two-way or four-way operation.

**What the audience should retain.** Data collection is a design step: it provides reasons to choose particular operating modes instead of assuming that splitting is always beneficial.

**Important distinction.** The present measurements are from fixed arrays. The reconfigurable fabric, concurrent scheduler and resulting speedups have not been demonstrated yet.

**Connection to the next slide.** Explain why the selected matrix shapes are relevant to the workloads an accelerator would encounter.

## 3. The workload changes—even when the hardware does not

**Timing: 0:55–1:45 — 50 seconds.**

**Purpose.** Establish the motivation for the experiment choices. A single application family can generate very different matrix shapes, so one large, aligned square GEMM is not an adequate test.

**Read the rows as three different stresses.** The small-batch projection has M=1 but K=N=4096. Large weight dimensions do not create a long stream: the array still processes only one input row per K/N tile. The long-sequence projection keeps K and N the same but raises M to 2048, isolating the opportunity to amortize loading and pipeline costs. The CNN stem example has M=12544, K=147 and N=64: plenty of streamed work, but dimensions that fit a 128×128 tile unevenly.

**Why the CNN dimensions matter.** For the illustrative 7×7 stem with three input channels, K=7×7×3=147. Under the selected im2col mapping, the many output positions form M and the 64 output channels form N. This makes the irregular dimensions interpretable rather than arbitrary.

**What the audience should retain.** Stream length and spatial fit are separate properties. Large total MAC counts do not guarantee high utilization.

**Important distinction.** These are layer-inspired dimensions from the workload definitions, not traced production kernels. Framework execution can change the effective GEMMs through batching, fusion and splitting.

**Connection to the next slide.** The hardware experiments are chosen to isolate these three stresses.

## 4. We varied size, shape and wave length separately

**Timing: 1:45–2:45 — 60 seconds.**

**Purpose.** Make the completed work concrete: what was simulated and what each comparison is intended to isolate.

**Array size.** The square sweep covers 16×16, 32×32, 64×64, 128×128 and 256×256. Changing size also changes the number of PEs, so this experiment measures the tradeoff between utilization and absolute completion time.

**Array shape.** The 64×256, 128×128 and 256×64 arrays all have 16,384 PEs. This isolates aspect ratio while holding compute capacity constant. These are separate monolithic configurations, not already implemented modes of a physical square fabric.

**Wave length.** On the 128×128 array, the tested limits are 32, 64, 128, 256, 512 and 1024 streamed rows. This isolates how much repeated loading and fill/drain can be amortized, and what buffering that requires.

**Explain the counts once.** There are 66,628 shapes on the 128×128 baseline, including a complete M,N=1…256 grid at K=128. A shared subset of 107 shapes runs on every one of the 18 distinct configurations. The studies overlap, so their configuration counts should not simply be added. The earlier 64×64 study is also complete; this talk concentrates on the expanded study.

**Controls and credibility.** Size and shape are compared with both fixed wave length and fixed buffer budgets. A cycle-level model supplies the counters, and the saved validation report passes direct-run and conservation checks. Identical independent waves are measured once and reused exactly; the study does not replace simulation with a timing formula.

**What the audience should retain.** Each experiment answers a different question, and cross-configuration results use the same workloads.

**Connection to the next slide.** Start interpreting the measurements by identifying the sources of lost capacity.

## 5. Loading and empty columns waste capacity differently

**Timing: 2:45–3:40 — 55 seconds.**

**Purpose.** Show why a single utilization percentage is not enough to choose a design change.

**Explain what the bars mean.** Each bar represents 100% of the available PE-cycles: all physical PEs multiplied by total execution time, including weight loading. The segments account for useful computation and different kinds of idle capacity. They are not consecutive blocks on a wall-clock timeline.

**Aligned case.** With M=K=N=128, all array rows and columns participate. Yet only 25.1% of capacity performs useful MACs. Weight loading consumes 25.1% as idle capacity, and pipeline fill/drain accounts for 49.8%. The issue is temporal overhead, despite a perfect spatial fit.

**Narrow case.** With M=1024, K=128 and N=8, the useful fraction is about 2.1%. Only eight of the 128 columns perform useful work in a wave. Unused-column capacity accounts for 63.0% of the total, while loading accounts for 32.8%. The larger M does not fix the empty columns; M is still processed in waves capped at 128.

**What the audience should retain.** Different losses need different remedies. Longer streams amortize repeated overhead; narrower effective arrays are a candidate for spatial mismatch.

**Important distinction.** The 25.1% figure is conditional on this serial-preload model and wave limit. It is not a universal ceiling for systolic arrays or a measured TPU efficiency.

**Connection to the next slide.** Even a near-aligned shape can create a poorly occupied wave or tile at its boundary.

## 6. Crossing a tile boundary creates a costly tail

**Timing: 3:40–4:35 — 55 seconds.**

**Purpose.** Explain why the experiment includes dimensions near boundaries, such as 127/128/129, instead of only powers of two.

**Reference point.** M=K=N=128 takes 510 cycles at 25.10% utilization. Each column changes just one dimension to 129, adding less than 1% useful work.

**M changes.** An additional M row creates a second wave containing one streamed row. Loading and pipeline costs are paid again. Total cycles rise to 893 and utilization falls to 14.45%.

**K changes.** An additional K element creates a second reduction tile with one active physical row. Partial sums still traverse the full physical height. Total cycles double to 1020 and utilization falls to 12.65%.

**N changes.** An additional output column creates a second N tile with one active column. It still pays substantial loading and drain costs. This case takes 893 cycles at 14.45% utilization.

**What the audience should retain.** A small dimension change can produce a large performance discontinuity. Tails must be evaluated explicitly, and the M, K and N mechanisms are not interchangeable.

**Connection to the next slide.** Investigate whether increasing the amount of work per wave can reduce the repeated overhead.

## 7. Longer waves help long sequences—not small batches

**Timing: 4:35–5:35 — 60 seconds.**

**Purpose.** Demonstrate both the benefit and the limitation of using more buffering to support longer streams.

**Orient the audience to the graph.** The horizontal axis is the maximum rows per wave, from 32 to 1024. The vertical axis is overall utilization. Each line uses the same 128×128 array and K=N=4096, with a different M. The labels double between points; describe the trend across these tested settings rather than treating the horizontal spacing as a linear slope per row.

**Long stream.** For M=2048, longer waves reduce the number of times loading and fill/drain are repeated. Increasing the wave limit from 128 to 1024 reduces cycles from 8.36 million to 2.88 million and increases utilization from approximately 25.1% to 72.8%.

**Short streams.** M=1 and M=32 already fit within the shortest tested wave. Their lines stay flat because increasing the maximum wave length does not create additional input rows to amortize the overhead.

**Explain the cost.** Each required buffer capacity scales with the wave length. Here both the A-input and output requirements rise from 16,384 to 131,072 words: eight times the capacity. This is a logical storage requirement, not a measured silicon-area multiplier.

**What the audience should retain.** More buffering is useful for long streams but cannot be a universal answer to low utilization.

**Connection to the next slide.** Another possible response is a smaller array, but it must be assessed using completion time as well as utilization.

## 8. Smaller arrays are busier—but take longer to finish

**Timing: 5:35–6:35 — 60 seconds.**

**Purpose.** Prevent the misleading conclusion that the most highly utilized array is necessarily the fastest.

**Read the figure.** Both panels use the same 107 workloads with wave_rows=128. The left bars show capacity-weighted utilization: summed useful MACs divided by summed PE-cycle capacity. The right bars show summed completion cycles in millions. These are different metrics and scales, so compare trends within each panel rather than the lengths of blue and green bars directly.

**Main trend.** The 16×16 array is 71.8% utilized but takes 2261.4 million cycles. The 256×256 array is only 13.2% utilized but takes 48.1 million cycles. The larger array has many more PEs, which can outweigh its lower efficiency.

**Most relevant comparison.** One 64×64 array reaches 38.1% utilization and takes 266.1 million cycles; one 128×128 reaches 23.4% and takes 108.3 million. Better per-core utilization has not produced a speedup because the smaller array has one quarter as many PEs.

**What the audience should retain.** The project must show that multiple smaller cores operating together finish sooner with the original total PE budget. A single small core's efficiency is not sufficient evidence.

**Important distinction.** Summed cycles are influenced heavily by larger GEMMs. These are dataset aggregates, not an application throughput measurement or four-core result.

**Connection to the next slide.** To isolate geometry from compute quantity, compare arrays with the same PE count.

## 9. Equal PE count, different shapes, different winners

**Timing: 6:35–7:35 — 60 seconds.**

**Purpose.** Show that geometry itself can change the best choice, even when compute resources are equal.

**Read the table.** All three arrays contain 16,384 PEs and use wave_rows=128. Entries are measured total cycles; lower is better. Highlighting identifies the fastest shape within each workload row. The three workloads have different amounts of work, so do not compare absolute numbers across rows as if they were equal tasks.

**CNN 1×1 expansion.** For (3136,64,256), the 64×256 array fits K=64 and N=256 in one spatial tile. It takes 12,686 cycles, versus 25,372 for the square and 69,944 for the tall array. A shorter, wider shape is a good match here.

**CNN stem.** For (12544,147,64), the 256×64 array fits the reduction depth and output width without a second K tile. It takes 68,796 cycles, compared with 87,416 for the square and 93,492 for the wide array. Its longer physical height has costs, but saving tiles wins in this example.

**CNN 3×3 layer.** For (784,1152,128), the 128×128 square takes 31,122 cycles, compared with 46,116 and 48,020 for the rectangles. Its dimensions balance the tiling and overhead costs better for this case.

**What the audience should retain.** No single aspect ratio is best for all these workloads. This is evidence for using workload dimensions in the mapping decision.

**Important distinction.** These are illustrative layer shapes and monolithic arrays. The table does not show concurrent subarrays, and the rectangles require different buffers under fixed wave length.

**Connection to the next slide.** Test whether those apparent geometry advantages survive a common storage budget.

## 10. Buffer limits change which shape wins

**Timing: 7:35–8:30 — 55 seconds.**

**Purpose.** Show why holding PE count constant is necessary but not sufficient for a fair architecture comparison.

**Read the bars.** Each row accounts for 107 workloads. Colored segments count cases with a sole fastest array; ties are a separate segment. The numbers are counts of workload wins, not utilization percentages, speedup percentages or speedup magnitudes.

**Fixed-wave row.** Every array uses wave_rows=128. The wide, square and tall arrays have 21, 11 and 10 sole wins, with 65 ties. But the wide array needs 8,192 A-input and 32,768 output words, the square 16,384 of each, and the tall array 32,768 A-input and 8,192 output words.

**Fixed-buffer row.** Each buffer is capped at 16,384 words. The rectangles must shorten their waves to 64; the square can keep 128. The sole wins become 13, 75 and 0, with 19 ties. The square's advantage grows because it preserves the longer wave within the imposed budgets.

**What the audience should retain.** Storage changes the feasible schedule and can change the best hardware shape. A result must state its buffer policy before being used to justify a design choice.

**Important distinction.** A shared budget is a capacity ceiling; not every configuration uses all of both budgets. It also does not model banking, bandwidth or conflicts.

**Connection to the next slide.** Combine these findings into practical requirements for the future mapper.

## 11. The data gives us three priorities for the mapper

**Timing: 8:30–9:15 — 45 seconds.**

**Purpose.** Translate observations into design priorities without claiming the future architecture already works.

**Short streams and thin tails.** Test smaller effective subarrays as candidates for reducing unnecessary traversal and matching the active rows/columns. This is a hypothesis motivated by the losses, not a demonstrated speedup or a fixed threshold.

**Long streams.** Retain combined operation and longer feasible waves as candidates. The wave sweep shows that amortization is valuable; always splitting would ignore a useful operating regime.

**Buffer limits.** Determine which modes and wave lengths fit the storage budget before ranking their cost. A mode that looks attractive with extra storage may be infeasible or slower under the actual limit.

**What the audience should retain.** The mapper needs more than total GEMM size. Relevant information includes M stream length, K/N fit, tail dimensions and available buffering. It must also account for whether enough independent work exists to occupy the cores.

**Connection to the next slide.** Those priorities define the next experiment: concurrent split execution under matched resources.

## 12. Can four cores beat one under the same budget?

**Timing: 9:15–10:00 — 45 seconds.**

**Purpose.** End with the specific unresolved research question and the experiment that will answer it.

**Explain the comparison.** One 128×128 array and four 64×64 cores both have 16,384 MAC PEs. The four smaller cores must execute concurrently for this to test the intended architecture. Two-way modes remain additional candidates, although the figure focuses on the clearest comparison.

**State what stays fixed.** Compare the same workloads, total PE count and aggregate buffer budgets. Define input/output service constraints and include routing, switching and any partial-sum reduction. Splitting M or N can assign disjoint output regions; splitting K requires combining partial sums, which has a cost.

**Define success.** Measure end-to-end completion cycles, including overhead. Whole-fabric utilization must count idle cores. Compare combined-only, always-split and adaptive choices, using both challenging shapes and aligned long-stream controls; report regressions as well as wins.

**What the audience should retain.** Phase 1 has identified where capacity is lost and which constraints alter the answer. Phase 2 must demonstrate that a resource-matched concurrent design recovers enough of that loss to run faster.

**Closing emphasis.** The contribution so far is a validated experimental basis for the architecture. Avoid ending with a claimed partitioning speedup that has not been measured.
