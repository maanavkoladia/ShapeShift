# ShapeShift rehearsal script

Deck: [ShapeShift_UT.pptx](ShapeShift_UT.pptx) or [PDF preview](ShapeShift_UT.pdf). Read the same script in PowerPoint Presenter View. Speakers 1–3 are suggested roles; replace bracketed names when rehearsing.

## Slide 1: ShapeShift
**Speaker 1**

Hi, we're Group 17. Our project is ShapeShift. We wanted to see whether a matrix multiplication accelerator could finish a workload sooner by regrouping the processing elements it already has. I'll cover the background and why shape matters. Then we'll explain what we built and walk through the results.

## Slide 2: Prior work
**Speaker 1**

Systolic arrays accelerate matrix multiplication by passing data directly between neighboring processing elements. That lets the grid reuse values as they move through it. FlexSA showed that smaller cooperating arrays can handle irregular matrix shapes in pruned CNN training. We took that idea as our starting point. Our question was what to do when we already know the dimensions and order of a whole workload. When should the accelerator change modes, and can we pick those modes cheaply enough that the savings hold up?

## Slide 3: Background: how a GEMM uses the array
**Speaker 1**

Here's what the three letters on the slides mean. M is the number of rows in A, K is the dimension we sum over, and N is the number of output columns. In our design, each processing element holds a weight from B. A values move right and partial sums move down. The physical rows correspond to K, the columns correspond to N, and M streams through over time. Even for a short tile, we still spend cycles loading the weights and waiting for the last outputs to leave.

## Slide 4: Motivation: one extra row costs another wave
**Speaker 1**

We held K and N at 128 and changed M from 128 to 129. The first case fits in one pass and takes 510 cycles. The extra row has to go through in a second wave. That means loading weights again and waiting for the pipeline again, so the total jumps to 893 cycles. Model layers can land on either side of boundaries like this. We wanted to find out when changing the grouping of the same processing elements would help.

I'll hand it over to [Speaker 2] to explain how we built that.

## Slide 5: Implementation: four modes, same PEs
**Speaker 2**

We divide the grid into four blocks. Combined mode connects all four. We can also split them into two row groups, two column groups, or four independent cores. At each boundary, the routing selects a value from the neighboring block or a fresh input. Our SystemVerilog prototype uses four four-by-four blocks for a total of 64 processing elements. We tested larger workload shapes on a software model. Inside each comparison the number of processing elements stays fixed, so we can isolate what the grouping changes.

## Slide 6: The scheduler chooses a mode for each GEMM
**Speaker 2**

The input is an ordered list of matrix dimensions. We estimate completion cycles for the legal modes, including compute and data movement. Then dynamic programming finds a low-cost path through the whole sequence while charging for mode changes. A split that looks good for one layer may be a poor choice if we have to switch right back. The scheduler can keep the array combined in that case. Once we've compiled a plan, we can cache it and use it again for the same workload and starting mode.

## Slide 7: Research methodology
**Speaker 2**

We compared fixed combined mode, always splitting four ways, and scheduled modes under matched resource budgets. On the RTL prototype we varied the operand and result rates and ran short sequences. The larger software model ran GEMM lists for CNNs and decoder workloads, with both designs allowed to tune memory policy. We also compared exact outputs, stalls, and per-cycle MAC activity against the reference. The software passed 41 tests, and the RTL checker caught all ten faults we injected.

## Slide 8: Multicast made four-way splitting pay off
**Speaker 2**

The fixed array took 63 cycles on this fixture. Splitting cut the compute part from 30 cycles to 14, but ordinary writes sent shared inputs twice. The full job ended up taking 81 cycles. Multicast lets one write feed both banks that need it. That cuts the source traffic from 128 words to 64, and the job finishes in 49 cycles. The split uses 14 compute cycles either way. The difference is how we deliver the data.

[Speaker 3] will show what happened across sequences and larger workloads.

## Slide 9: Choosing when to split improved the replay
**Speaker 3**

This table covers four sequences at three port settings for each delivery method. A speedup above one means the sequence used fewer cycles than fixed. Always splitting with unicast is well below one. The Python scheduler usually helps, but some choices ran into a slow result port. The bottom row uses measured RTL costs to choose the mode. With multicast it won all twelve settings and reached 1.116 times the fixed baseline on a geometric mean. That shows what better mode and mapping choices can recover in these cases.

## Slide 10: Cycle savings held with matched memory
**Speaker 3**

For the larger study we used a 128-by-128 software model. We give both sides the same storage and bandwidth, and the fixed array can pick its best tested memory policy for each multiplication. The ranges here cover three bandwidth settings. The adaptive schedules saved between 11.8 and 29.5 percent of cycles across these CNN and decoder GEMMs. Those are GEMM results. A full application would also spend time on other operations, including softmax and managing the decoder's key-value cache.

## Slide 11: Planning overhead can erase a cycle win
**Speaker 3**

The last question is whether it takes too long to choose the schedule. Here we add measured CPU planning time to simulated execution at an assumed one gigahertz. For this decoder step, fixed takes about 5.04 milliseconds. The cold heuristic takes 4.46, while the cold neural planner takes 9.01. Reusing a compiled plan takes about 3.09 including the cache lookup. The offline profile cost is outside that request, so reuse makes sense when we know we'll see the same shapes again.

## Slide 12: What we learned
**Speaker 3**

Our experiments show when changing the array shape can save cycles and when moving data can erase the gain. For workloads we expect to repeat, we can compile a schedule ahead of time and reuse it. We still need matched synthesis and place-and-route to find out what configurability costs in clock frequency and area. Thanks. We're happy to take questions.

## Likely Q&A

**Could routing overhead erase the cycle win?** Yes. The 49-versus-63-cycle fixture needs the configurable design to run above 49/63, about 77.8% of fixed frequency, to finish sooner. Routed timing remains open.

**What makes the baseline fair?** The two designs share the PE and storage budgets within each study. The RTL baseline uses the same array RTL with flexible routing disabled. In the large model, fixed can tune memory policy per layer too.

**What can go wrong when you split?** Operand duplication and additional partial results can saturate the ports. A narrow split also can create more K tiles. We keep combined mode in the search so the scheduler can account for those cases.

**Were these full model runs?** No. We used ordered GEMM shapes derived from model architectures and synthetic fixtures. The results measure those operations and their modeled data movement.

**Did the neural planner help?** It can select a schedule without profiling target shapes, but it cost too much for the one-shot example. A heuristic or cached plan gave better total time there.
