# ShapeShift: 8-minute talk script

Slides: `presentation/slides.pdf` (1 title slide + 10 content slides). The timings assume 140 words per minute.

Speaking time is split evenly into three blocks. You said you'll decide the split yourselves, so the speakers are **Speaker 1/2/3**. Replace them with names.

| Speaker | Slides | Words | Est. time |
|---|---|---|---|
| **Speaker 1** | 1–4 (title, problem, baseline, architecture) | 364 | 2:36 |
| **Speaker 2** | 5–7 (design decisions, verification, RTL result) | 375 | 2:40 |
| **Speaker 3** | 8–11 (replay, scale, lessons, conclusion) | 374 | 2:40 |
| **Total** | 11 slides | 1,113 | 7:57 |

Word counts cover spoken text only (transition lines included). Recount with `python3 presentation/count_words.py`.

---

## Slide 1: Title (0:10)
**Speaker 1**

Hi everyone. We're Group 17, and our project is ShapeShift: shape-aware scheduling for a partitionable systolic array. I'm [Speaker 1], with [Speaker 2] and [Speaker 3].

## Slide 2: The problem: one array shape does not fit every GEMM (0:51)
**Speaker 1**

Neural networks spend most of their time on matrix multiplications, or GEMMs, and accelerators like the TPU run them on systolic arrays: big grids of multiply-accumulate units. The catch is that the grid has one fixed shape, and real layers come in every shape: skinny, short, and full of leftover tail tiles. This plot is from our cycle-accurate model of a 128 by 128 array. With M equal to 128, the job takes 510 cycles. Add one single row, M equals 129, and it jumps to 893 cycles, because that one extra row needs a whole new pass with a fresh weight load. Our goal was to get more useful work out of the same processing elements, without adding hardware.

## Slide 3: Baseline: a cycle-accurate fixed array (0:45)
**Speaker 1**

Before designing anything, we built the baseline. It's a register-level Python model of a weight-stationary array, where K maps to rows, N maps to columns, and M streams through. We froze it by hash so every later tool checks against the same reference. We then measured 66,628 GEMM shapes on a 128 by 128 array. This heatmap shows utilization across M and N, and you can see sharp drops at every tile boundary. Even a perfect fit, 128 by 128 by 128, only reaches 25.1 percent utilization once you count weight preload and pipeline fill and drain. So both shape mismatch and fixed overhead matter.

## Slide 4: Architecture: same PEs, four shapes (0:50)
**Speaker 1**

Our design keeps the processing elements but lets the array change shape. Four blocks can run as one combined array, as two halves split by rows, as two halves split by columns, or as four independent cores. The total PE count and buffer budget never change. Along the bottom is the software flow: we take a model's ordered list of GEMMs, cost each one in every mode, and a scheduler picks the mode sequence, which becomes tile descriptors for the fabric. We built this at two scales: a 64-PE SystemVerilog prototype made of 4 by 4 blocks, and a 128 by 128 software model.

*Transition (Speaker 1):* [Speaker 2] will now explain the decisions that made this actually pay off.

## Slide 5: Key design decisions (0:50)
**Speaker 2**

Thanks. Our proposal said we would pick the mode with the best utilization. That turned out to be wrong, so the first decision was to optimize total cycles instead, counting operand loading, output traffic, and mode switches. Second, we schedule the whole sequence with dynamic programming, the recurrence at the bottom, so we only switch modes when it pays for the switch. Every geometry change is charged a cost, and ties go to the path with fewer switches. Third, we added multicast operand writes, which I'll show in a moment. Fourth, we plan offline. Exhaustively profiling one workload took 8.16 to 42.18 seconds, but once a plan is cached, a lookup takes just 5.2 to 6.6 microseconds.

## Slide 6: Verification: everything checked against the reference model (0:49)
**Speaker 2**

Every result is checked against that frozen reference with exact integer comparison. The model audit passes seven configurations, and the software has 41 unit tests, including the scheduler against brute force. The RTL testbench checks, every clock, which processing elements fire, and checks every output's coordinate and value. That passes 88 configurable and 51 fixed cases by default, and 348 and 311 cases in a longer random run. The testbench also randomizes backpressure and input stalls, and changes modes while a job is still in flight. To make sure the checker can actually fail, we injected ten bugs, and it caught all ten. Finally, our cycle estimator matches all 1,632 saved RTL measurements exactly.

## Slide 7: Result 1: splitting only pays with multicast (1:02)
**Speaker 2**

Here's our most important lesson, measured in RTL simulation. It's an 8 by 4 by 8 GEMM with a link of two operand words per cycle. The fixed array takes 63 cycles. Four-way split cuts compute from 30 cycles to 14, so we expected a big win. Instead it took 81 cycles. The reason is the gray bar: with ordinary writes, each core needs its own copy of the operands, so loading doubles from 32 to 64 cycles. Our fix was multicast: one write fills both cores' banks, cutting source words from 128 back to 64. Now four-way takes 49 cycles, 1.29 times faster than fixed. And it isn't a lucky operating point. With multicast, the best split beat fixed at every operand and result rate we tested, by 1.04 to 1.84 times.

*Transition (Speaker 2):* That's one GEMM. [Speaker 3] will show what happens across whole workloads.

## Slide 8: Result 2: a scheduler beats fixed and always-split (0:49)
**Speaker 3**

Thanks. Here we replayed 12 sequences of GEMMs in the RTL, comparing against the fixed array. The gray bars use ordinary writes, and the blue bars use multicast. Always splitting four ways is a bad default. Without multicast it's 0.704 times, so a big slowdown, and even with multicast it barely breaks even. Our scheduler, using measured RTL costs, picks the right mode per GEMM, including staying combined when that's better. In the mixed sequence, for example, it keeps the aligned GEMMs combined and splits only the narrow and short-K ones. It won all 12 replays, at 1.116 times geometric mean with multicast. Our simpler Python-model scheduler got most of that gain, at 1.081.

## Slide 9: Result 3: at scale, with a matched memory system (0:38)
**Speaker 3**

We then went back to the 128 by 128 model and added a matched memory system, with the same 16,384 processing elements in both designs. To be fair, the fixed array also gets to pick its best memory policy for every layer. Across ResNet-50, VGG-16, and an illustrative decoder in prefill and decode, at three memory bandwidth settings, ShapeShift needs 11.8 to 29.5 percent fewer cycles. The savings are largest, 21.2 to 29.5 percent, at the widest memory setting, and still 11.8 to 17.1 percent when bandwidth is limited.

## Slide 10: Challenges and lessons (0:37)
**Speaker 3**

Not everything worked the first time. Our first cost model ignored output beats, so it lost three of 24 RTL settings where the result port was the bottleneck; we rebuilt it to count every beat. Duplicate writes erased kernel gains until multicast. And planning itself has a cost: on this decoder step, a cold neural-network planner takes 9.01 milliseconds, slower than the fixed array's 5.04, while a cached plan finishes in 3.09. A cold heuristic, at 4.46, still beats fixed. Deep reductions should also just stay combined.

## Slide 11: Conclusion and future work (0:36)
**Speaker 3**

To wrap up: we met our goal of fewer cycles with the same processing elements, from 63 to 49 cycles in RTL, 1.116 times across replays, and up to 29.5 percent at scale. What's still open is physical timing. The flexible design must keep at least 77.8 percent of the fixed clock, so synthesis is next, along with hardware accumulation and a full-size RTL. Our takeaway: fit the array to the GEMM, but count every cycle. Thank you, and we're happy to take questions.

---

## Likely Q&A

**Q1. These are cycle counts. Couldn't the mode multiplexers slow the clock and erase the gain?**
Yes, and that's the main open item. Wall-clock time improves only if the configurable clock is at least C_adaptive / C_fixed of the fixed clock: 49/63, or 77.8 percent, on the fixture. Across replays, the break-even clock loss is 6.5 percent (unicast) and 10.4 percent (multicast). The Vivado scripts are written but have not been run, because we only had Vivado Lab, which can't synthesize. By inspection, split mode adds one 2:1 mux on the row-3-to-4 partial-sum path, and the critical step-enable fan-out exists in both designs.

**Q2. Is the comparison fair? The adaptive design could be getting extra resources.**
Every comparison holds PE count and buffer capacity equal. The RTL fixed baseline is built from the same source with mode routing tied off, and it has the same 192 bytes of operand storage. The configurable design held in combined mode tied fixed in all 12 replays. In the memory study, the fixed array also gets to choose its best memory policy per layer.

**Q3. How do you know the RTL is correct and not just matching a buggy model?**
The model is checked against an independent closed-form timing formula and against exact integer matrix multiplication. The RTL is checked against the model every clock (MAC bitmap, outputs, stall accounting). We also injected 10 deliberate bugs, and the checker caught all 10. One example is a multicast bug that skipped the second bank, which produced 60 value mismatches.

**Q4. Why not just pick the mode with the highest utilization, as the proposal said?**
Per-GEMM utilization ignores data movement and mode switches. Always-four-way with ordinary writes won only 1 of 12 replays (0.704× geomean), even though its kernels are faster. Optimizing total cycles over the whole sequence, with switch costs, is what made the gains hold.

**Q5. Are ResNet, VGG and the decoder real traces?**
No. They are illustrative GEMM shapes derived from published layer dimensions, not profiled runs, and we count dense GEMM arithmetic only. Softmax, normalization and framework overhead are excluded.

**Q6. When does ShapeShift not help?**
It doesn't help when the reduction dimension K is deeper than a split core, because extra K tiles add descriptors and partial-output traffic. For example, (16,8,8) takes 146 cycles four-way against 135 fixed. It also doesn't help on narrow operand links without multicast, or when planning is done cold for a single use. In those cases the scheduler stays combined.
