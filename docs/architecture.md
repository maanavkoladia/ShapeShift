# Hardware contract and accuracy boundaries

This is a fixed-array Phase 1 baseline, not a reproduction of FlexSA or TPU RTL.
All dimensions are positive. Compute C = A[M,K] B[K,N], initially C = 0.

## Dataflow and state

The right-hand operand is stationary: PE (r,c) holds B[k0+r,n0+c].
This is normally called weight-stationary for an inference GEMM. FlexSA calls
its preloaded-operand organization input-stationary; names alone do not specify
which operand is held. Here K maps to physical rows, N to columns, and M to time.
Small K or N wastes spatial capacity; small M reduces pipeline amortization.
An output-stationary M-by-N occupancy formula is NOT applicable to this model.

Every PE has a stationary weight, one activation output register, and one
partial-sum output register. Tokens carry M-row tags; missing tokens are bubbles.
Each step reads only old neighbor registers and commits new registers together.
Activations travel right one PE per clock; partial sums travel down one PE per
clock. A useful MAC takes one clock. Zero-valued valid operands still count as
useful dense MACs. No zero skipping or sparsity compression is modeled.

## Scheduling and buffers

Loop order is N tile, M wave, K tile. Tile width is min(cols, remaining N),
tile depth is min(rows, remaining K), and wave length is min(wave_rows, remaining
M). The default wave_rows is 128, a configurable project assumption, not a
measured industry standard. The same value should be held fixed when comparing
array sizes unless buffer capacity is deliberately part of the experiment.

Each wave loads a padded R-by-C weight tile through the top edge. Rows are
injected in reverse order over R clocks, including padded zero rows. Weights
then remain stationary during execution. There is no shadow weight bank,
inter-wave overlap, or automatic weight retention between M waves.

At execution clock t (starting at zero), row r injects A[m0+t-r,k0+r]
when 0 <= t-r < wave length and r < active K depth. Column c injects a
zero initial sum tagged t-c when that tag is valid. At PE (r,c), matching
activation/sum tag i arrives at t = i+r+c. Rows beyond active K depth bypass
the MAC but still forward sums one registered hop per cycle. Inactive columns
remain idle. Outputs always exit the physical bottom row; there is no early
exit from a short K tile.

The output buffer accepts one partial output per active column per cycle and
adds it to the previously accumulated K tiles. This boundary accumulation is
assumed available at the same receiving edge and does not count as a PE MAC.
All K tiles complete before the next M wave. Output buffer capacity must be
at least wave_rows * cols accumulation words; nonstationary input buffering
must support wave_rows * rows words. These are required capacities, not an
implemented SRAM bank/conflict simulator.

## Cycle derivation (independent of the execution loop)

For a wave of size (m,k,n) on physical R-by-C hardware:

- Preload: R clocks.
- Each useful PE performs m MACs; useful MACs = m*k*n.
- Last result is received at zero-based execution clock m+R+n-3.
- Execution duration, including fill/drain: m+R+n-2 clocks.
- Total wave duration: m+2R+n-2 clocks.

The final MAC can precede final output reception if k < R. Those forwarding
cycles are included in completion time. Wave durations add because scheduling
is serial. The simulator does not use this formula to schedule completion:
it waits for every tagged output and checks for duplicates and tag mismatch.

## Metrics

Overall MAC utilization = M*K*N / (R*C*total_cycles), including weight loading.
Execution MAC utilization uses only execution cycles, still including pipeline
fill/drain. Both use ALL physical PEs in the denominator, including idle PEs.
Per-PE utilization = pe_mac_counts[r][c] / total_cycles. Utilizations are fractions
from 0 to 1. Aggregate multiple workloads by summing MACs and capacity-cycles,
not by averaging percentages unless a workload-weighted mean is intended.

Trace cycle 0 is the first loading clock. A trace record describes activity at
that clock edge; the last record's index plus one is completion cycles.
`weights_in` counts valid B words, excluding padded shifts; `activations_in`
counts valid A words entering the left edge. They are ARRAY boundary counts,
not DRAM traffic. `partial_outputs` counts every K-tile result;
`final_outputs` counts only completed C elements after the last K tile.

Latency in seconds is emitted only when a clock frequency is supplied. It is
an assumed conversion, not a timing-closure claim or Python runtime.

## Scope limits

Ideal local operand availability and output-buffer service: no DRAM latency,
bandwidth stalls, SRAM conflicts, global-buffer transfers, or host overhead.
Completion means final output in the modeled output buffer, not host memory.
Serial loading/scheduling can be slower than an overlapped implementation;
ideal memory can be faster than real hardware. Results are conditional on this
contract, not universal hardware bounds.

Numeric mode uses exact unbounded Python integers to validate mapping and sums.
It does not emulate INT8 overflow, BF16/FP32 rounding, FMA, or multi-cycle MACs.
Shape-only mode follows the same PE/token operations without allocating the
full input/output matrices. Runtime remains proportional to simulated clocks
times physical PE count; this deliberately is not a fast analytical sweep.

## Sources and relationship to the proposal

- [Lym and Erez, FlexSA (2020), sections II, V-VII](https://arxiv.org/html/2004.13027).
  FlexSA motivates a preloaded stationary operand, K/N spatial tiling, bounded
  M waves, and flexible subarrays. This implementation contains only the fixed
  baseline. Its four reconfiguration modes, inter-core sharing, compiler,
  mixed precision, memory system, and published performance are not reproduced.
- [Google Cloud TPU architecture](https://docs.cloud.google.com/tpu/docs/system-architecture-tpu-vm).
  Provides an industrial precedent for preloaded parameters and systolic
  accumulation. No claim is made that this simplified timing matches a TPU.
- Local proposal: [DynamicSystolicArray_Project.pptx](course/DynamicSystolicArray_Project.pptx), slide 5; alternative proposal,
  slide 4. Phase 1 compares fixed 8/16/32/64 arrays with utilization heatmaps.
  The model supports those sizes; workload collection and sweeps remain future work.
