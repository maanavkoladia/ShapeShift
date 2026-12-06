# ShapeShift RTL implementation and verification handoff

Build a small, synthesizable ShapeShift fabric and verify it against the
repository's Python model. The prototype should establish functional
correctness, wave timing, and the cost of changing physical PE boundaries.
Host software supplies the plan. The RTL controller applies the plan and
executes the work.

## Deliverables

- SystemVerilog RTL for the weight-stationary PE datapath, a fabric made of
  four 4×4 blocks, and the execution and configuration controller.
- A testbench and a reproducible simulation command. Generate numeric and
  cycle expectations from the existing Python model. Test all advertised
  modes and fail the test command on an output or timing mismatch.
- A fixed 8×8 baseline and a configurable 64-PE implementation, with matching
  arithmetic and test interfaces. Provide a reproducible Vivado synthesis
  and implementation script that takes the target part and clock period as
  inputs. Collect reports if a compatible part and tools are available.
- A short results record with test status, measured cycles, configuration
  switch costs, synthesis or route status, and outstanding work. Put new
  RTL and its working files under `rtl/` and keep generated tool work
  directories out of source control.

The first passing milestone is a fixed array and a configurable array
demonstrating combined and two-way row split. Then add the column and
four-way split paths and their regressions. Optional work includes a shared
operand multicast path, cross-core K splitting and reduction, and a board
wrapper. The complete 128×128 fabric, on-device neural inference, DDR, and
AXI integration are outside the first prototype. DDR and host overhead
remain outside the kernel timing experiment.

## Reference and arithmetic contract

Use [the architecture contract](architecture.md) and
[`systolic/model.py`](../systolic/model.py) for the fixed core behavior.
Keep that simulator and the earlier benchmark artifacts intact. The Python
fabric, memory, and replay experiments supply system-level assumptions and
motivation for a hardware timing measurement.

- Compute dense `C[M,N] = A[M,K] × B[K,N]` with weight-stationary B. Physical
  rows map to K, columns map to N, and M advances in time.
- Use signed 8-bit inputs and weights and signed 32-bit partial sums and
  accumulators. Test values must keep the mathematical sums within signed
  32-bit range so they can be compared directly with Python integers.
- On physical `R × C` hardware, load the padded weight tile for **R enabled
  clocks**. Inject reversed physical rows from the top. Hold B stationary
  during execute. Activations move right and partial sums move down by one
  registered hop per enabled clock.
- At zero-based execute clock `t`, row `r` injects the activation tagged
  `t-r` when the tag and K row are valid. Column `c` starts a zero sum
  tagged `t-c` when that tag is valid. Rows beyond active K forward sums to
  the physical bottom. Columns beyond active N carry no output tokens.
- Read old PE state and commit new state together. Valid zero operands still
  count as useful MACs. Track valid bits and enough row identity to assemble
  every output exactly once. A simulation-only tag checker is acceptable
  if the hardware produces equivalent output coordinates deterministically.
- Each initial descriptor may issue one output tile with one K wave.
  A logical job that spans multiple K tiles must accumulate corresponding
  partial outputs before marking C final. For the early milestone, a
  testbench may drive the K-tile sequence explicitly. If the RTL supports
  multi-K jobs, verify accumulation and final-output flags in hardware.

## Geometry and controller

Lay out the 4×4 blocks in a 2×2 physical grid. Mode selection changes routing
and boundary injection on this one grid.

| Mode | Active geometry | First demonstration mapping |
|---|---|---|
| Combined | One 8×8 | One output tile |
| Row split | Two 4×8 | Two disjoint M ranges |
| Column split | Two 8×4 | Two disjoint N ranges |
| Four-way | Four 4×4 | A 2×2 grid of disjoint M and N ranges |

Use a documented ready/valid command carrying the mode and each active
logical array's valid M, K, N tile extents and output offsets. A portable
test harness can preload signed A and B into local operand storage and
collect results into a scoreboard. Record packed lane order, input layout,
job start, result-valid and result-ready behavior, output coordinates, and
completion semantics in the RTL README. Physical links between enabled
neighbors must carry the same registered stream that a monolithic array
would use. A split boundary starts its own input stream and drains locally.

For the first prototype, use a shared step enable so a blocked output or
unavailable input can stall the whole in-flight wave without skewing the
tags or corrupting PE state. Hold a pending result stable until it transfers.
Apply a requested mode only at a safe boundary after outstanding results
have transferred. A requester may hold a mode request valid while busy.
The controller must document when that request is accepted and when the new
mode is ready. Verify that a queued change neither discards old outputs nor
starts work under the wrong geometry.

## Verification and timing fixtures

With kernel operands ready, outputs accepted, and no overlap, compare
enabled clocks from the first weight preload through acceptance of the
last modeled output. The expected duration of a core wave is
`m + 2*R + n - 2` clocks. Score concurrent ideal jobs by the slowest
core. Measure descriptor, buffering, handshake, or mode-switch cycles
separately if the RTL adds them. Use output receipts to mark completion.

### Golden replay for one shared workload

Use one dense GEMM `(M,K,N) = (8,4,8)` in all four modes. Slice A and B
by the output coordinates, run the logical cores concurrently, and assemble
exactly the same 8×8 C. All four paths must account for **256 useful MACs**
and **64 final results**.

| Mode | Job per logical core `(m,k,n)` | Expected enabled clocks |
|---|---:|---:|
| Combined | (8,4,8) | 30 |
| Row split | (4,4,8) | 18 |
| Column split | (8,4,4) | 26 |
| Four-way | (4,4,4) | 14 |

These are kernel fixtures with operands ready. A shared-port timing test
must enforce the same external service rate for fixed and configurable
designs, and report its elapsed cycles separately.

### Required regression cases

1. Check the uniform workload above, deterministic signed inputs, all-zero
   operands, and signed INT8 edge operands. Assemble all logical outputs
   and compare with exact Python matrix multiplication.
2. Check `(3,2,5)` on combined 8×8, including K padding and the N and M
   tails. Expect **22 enabled clocks** and **15 output coordinates**. In
   column split, also exercise two active N tiles of different widths.
3. Check the smallest legal tile and a second job with different weights in
   the same mode, to catch stale state. If multi-K jobs are supported, check
   combined `(3,9,5)` with K tiles of 8 and 1. Expect **44 enabled
   clocks**, **30 partial outputs**, and **15 final outputs** under serial
   wave timing.
4. Assert output backpressure mid-wave and at the final output. Verify
   stable pending data, no duplicates or missing outputs, correct output
   coordinates, and elapsed cycles that include the stall. Exercise an
   input stall as well if the RTL supports streaming inputs.
5. Request a mode change while the old job still has in-flight results.
   Run a second job after the change and verify both against Python. Report
   request-to-ready time and the drain portion separately where observable.
6. Add deterministic randomized signed cases across legal modes, tile tails,
   and stalls. Run the small fixed-model Python audit alongside the RTL tests.
   If multicast is implemented, check delivery to multiple cores, including
   a stalled consumer, and distinguish accepted source transfers from
   per-core deliveries.

An existing reference command for the combined tail fixture is:

    python -m scripts.cli.simulate --m 3 --k 2 --n 5 --rows 8 --cols 8 --wave-rows 8 --detailed-trace --trace rtl/build/tail.jsonl

Use `--matrices PATH` with a JSON object containing `a` and `b` for
signed numeric fixtures. For split tests, invoke the fixed simulator
independently per logical array using its physical rows, columns, and
assigned matrix slices. Use [`scripts/checks/verify_model.py`](../scripts/checks/verify_model.py) to
check the reference timing and tag invariants.

## Fair Vivado or FPGA comparison

- Keep device, clock constraints, arithmetic width, storage budgets, memory
  service assumptions, and stimulus identical. The fixed version should
  have combined routing hard-wired or constant-folded. Synthesize the
  configurable version with switchable modes intact. Compare on one 64-PE
  grid per design.
- After synthesis and implementation, record the tool/version, target part,
  clock constraint, post-route setup and hold slack, unconstrained paths,
  and LUT, FF, DSP, and BRAM counts. Use the same clock-period sweep for both
  designs and report the fastest tested period meeting timing. Identify the
  critical path and whether it crosses mode routing, data steering, or
  compute. Without routed reports, label results as RTL simulation or
  synthesis estimates, as applicable.
- If a board is available, use the same test harness for both designs.
  Measure the cycle count from accepted work through accepted completion.
  Capture mode request, mode ready, job acceptance, backpressure, and final
  output with counters or ILA. Report the actual board clock and calculate
  elapsed kernel time as measured cycles divided by that frequency. A
  common-clock run isolates cycle savings. Runs at the designs' separately
  validated clocks show the latency impact of timing closure.
- The file deliberately leaves the board and FPGA part open. Use the
  available target and record it. Treat an RTL or FPGA result as evidence
  about this prototype size and interface.

The system-level replay found that roughly a 9% lower clock could erase
the long-prompt cycle gain in one stress case. That motivates measuring
clock loss and mode-switch latency in hardware. Use the actual prototype
cycle ratio when judging the prototype. [ShapeShift replay](replay.md) ·
[AMD Vivado timing signoff](https://docs.amd.com/r/2024.2-English/ug906-vivado-design-analysis/Verifying-Timing-Signoff) ·
[AMD Integrated Logic Analyzer](https://docs.amd.com/r/2024.2-English/ug908-vivado-programming-debugging/ILA)
