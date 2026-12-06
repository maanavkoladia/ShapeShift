# ShapeShift RTL prototype

A synthesizable 64-PE weight-stationary fabric made of four 4×4 blocks. It
runs as one 8×8 array, two 4×8 arrays (row split), two 8×4 arrays (column
split), or four 4×4 arrays. It is verified cycle by cycle against
[`systolic/model.py`](../systolic/model.py). Measured results and open work
are in [RESULTS.md](RESULTS.md). The contract is set by
[docs/rtl_handoff.md](../docs/rtl_handoff.md) and
[docs/architecture.md](../docs/architecture.md).

```
rtl/
  src/ss_pkg.sv          constants, command layout, core_of()
  src/ss_pe.sv           PE: stationary weight, activation and psum registers
  src/ss_block.sv        4x4 PE block
  src/ss_fabric.sv       2x2 blocks, boundary muxes, operand storage, controller
  src/ss_fixed8x8.sv     fixed baseline top   (ss_fabric CONFIGURABLE=0)
  src/ss_config64.sv     configurable top     (ss_fabric CONFIGURABLE=1)
  src/ss_synth_top.sv    registered-I/O harness for Vivado (both designs)
  tb/tb_ss.sv            stimulus-driven testbench (same TB for both tops)
  tb/gen_vectors.py      stimulus + expectations from systolic.Simulator
  tb/check.py            log-vs-model checker
  run_regression.py      one-command regression
  scripts/fetch_tools.sh fetch Verilator without root (Ubuntu/Debian)
  vivado/build.tcl       OOC synthesis + place + route for one design/period
  vivado/sweep.py        same period sweep for both designs
```

## Running

```bash
python3 rtl/run_regression.py                 # model audit + both designs, 40 random cases
python3 rtl/run_regression.py --random 400 --seed 2024 --skip-audit
```

You need Python 3.10 or later, Verilator 5 with `--timing`, and a C++20
compiler (g++ 10 or later; the runner picks `g++-13` if the default `g++` is
too old). If `verilator` is not on `PATH`, run `rtl/scripts/fetch_tools.sh`.
The script unpacks the Ubuntu package into `~/.cache/shapeshift-tools`.
GNU Make cannot build in a path that contains spaces, so when the repository
path has one, the runner copies sources to `$TMPDIR/shapeshift-rtl-<uid>/`.
Logs, expectations, and `results.json` go to `rtl/build/<fixed|config>/`.
That directory is ignored by git.

The runner does the following, and exits non-zero on any mismatch:

1. Run `scripts/checks/verify_model.py`.
2. Run the handoff reference command
   `python -m scripts.cli.simulate --m 3 --k 2 --n 5 --rows 8 --cols 8 --wave-rows 8 --detailed-trace --trace rtl/build/tail.jsonl`.
3. For each design, generate vectors, build with Verilator, simulate, and run
   `check.py`.

## Microarchitecture

**PE** (`ss_pe`). Each PE holds an 8-bit weight `w_q`, an activation register
(`a_q`, `a_v_q`), and a 32-bit partial-sum register (`p_q`, `p_v_q`). State
changes only when the shared `step` is high. A LOAD step shifts the weight
chain down one row and clears both valid bits. An EXEC step moves the
activation right and the partial sum down. The new partial sum is
`p_in + a_in*w_q`, a signed INT8×INT8 product sign-extended into INT32, when
the local row is below K. Rows at or beyond K forward `p_in` unchanged. Every
neighbor read uses old registers, and all registers commit together.
`mac_fire` (`row_act & a_v_in & p_v_in`) counts useful MACs, including MACs
on valid zero operands.

**Block and fabric.** The 4×4 blocks form a 2×2 grid. Only these four block
inputs change with the mode:

| Boundary | Combined / not split | Split |
|---|---|---|
| West of block column 1 (activations into physical col 4) | east output of block column 0 | split-edge activation injection (`col_split`) |
| North of block row 1 (weights into physical row 4) | south weight output of block row 0 | split-edge weight injection (`row_split`) |
| North of block row 1 (partial sums into physical row 4) | registered sums from row 3 | new zero sums (`row_split`) |
| Results | physical row 7 only | rows 3 and 7 (`row_split`) |

Between enabled neighbors, every link carries the same registered stream as
the monolithic 8×8 array. `mode_q[0]` is `row_split` and `mode_q[1]` is
`col_split`. With `CONFIGURABLE=0`, both are the constant 0, so synthesis
hard-wires every mux to the combined routing. Only core 0 exists, and result
lanes 0–7 are constant zero. Arithmetic, storage, controller, and ports are
the same source in both designs.

**Controller.** The FSM has three states: IDLE, LOAD, and EXEC. One counter
`cnt` serves every logical core, because all cores in a mode have the same R
and start together.

- LOAD takes R enabled clocks (R = 8 in combined and column split, 4 in row
  split and four-way). Step `p` injects padded physical row `R-1-p` from the
  top or split edge. Weights in rows at or beyond K, or in columns at or
  beyond N, are zero.
- EXEC clock `t`: local row `r` injects the activation tagged `t-r` when
  `r < k` and `0 <= t-r < m`. Local column `c` starts a zero sum tagged
  `t-c` when `c < n` and the tag is in range. These injections are computed
  one step ahead and registered (`ai_*`, `pi_*`), so the PE multiply path
  starts at a flop.
- Each core counts the outputs it receives. The job ends on the enabled
  clock in which every valid core has received `m*n` outputs. That is clock
  `max(m+R+n-2)`, counting from 0, from the first EXEC clock.

**Shared step enable.**

```
any_out   = EXEC && |lane_v
res_valid = any_out && !out_taken
step      = busy && !in_stall && (!any_out || out_taken || res_ready)
```

`out_taken` is set when a result transfers on a clock where `in_stall`
blocks the step. That result is not offered again, and the step waits only
for the input. `out_taken` clears on the next step. A stall freezes every PE,
counter, and injection register, so the tags cannot skew. A pending result
stays bit-for-bit stable until it transfers. The testbench checks this
every cycle.

## Interfaces

All signals are synchronous to `clk`. `rst_n` is an active-low synchronous
reset.

### Mode request

| Signal | Dir | Meaning |
|---|---|---|
| `mode_req_valid`, `mode_req_mode[1:0]` | in | Requested mode: 0 combined, 1 row, 2 column, 3 four-way. Hold valid until accepted. |
| `mode_req_ready` | out | High while IDLE, which means the previous job's results have all transferred. |
| `mode_cur[1:0]` | out | Mode applied to the routing. It is constant 0 in the fixed design. |
| `mode_rdy` | out | `IDLE && !mode_req_valid`: the fabric is idle in `mode_cur`, and a matching command is accepted this cycle. |

- **Accept.** A request is accepted on the first clock with
  `mode_req_valid && mode_req_ready`. While a job is running, the request
  waits until that job's last result has transferred. Old outputs are never
  discarded.
- **Ready.** `mode_cur` changes at the accept edge. The new mode is ready on
  the next cycle, when `mode_rdy=1` and `mode_cur` is the new mode.
- **Cost.** An idle switch takes 1 cycle from request to ready. While a job
  is in flight, the cost is the drain time plus 1 cycle. See RESULTS.md.
- **No reconfiguration state.** Every job reloads its weights and flushes
  token valid bits during LOAD, so no other state needs reconfiguring.
- **Priority.** A pending mode request beats a pending command. A command
  whose mode differs from `mode_cur` is not accepted (`cmd_ready=0`), so a
  job queued behind a switch cannot start under the old geometry.
- **Fixed design.** The fixed design accepts mode requests but stays
  combined. Host software must send only mode 0 to it.

### Job command (`cmd_valid`, `cmd_ready`, `cmd_data[186:0]`)

`cmd_ready = IDLE && !mode_req_valid && cmd_data[1:0] == mode_cur`.

| Bits | Field |
|---|---|
| `[1:0]` | mode; must equal `mode_cur` |
| `[2]` | `k_last`: copied to `res_final`. Set it on the last K tile of a logical job. |
| `[3+46q +: 46]` | descriptor for logical core `q` (0–3), LSB first: |
| &nbsp;&nbsp;`[15:0]` | `n_off`: output N coordinate of local column 0 |
| &nbsp;&nbsp;`[31:16]` | `m_off`: output M coordinate of tag 0 |
| &nbsp;&nbsp;`[35:32]` | `n`: active columns, 1..C |
| &nbsp;&nbsp;`[39:36]` | `k`: active rows, 1..R |
| &nbsp;&nbsp;`[44:40]` | `m`: wave rows, 1..16 (combined, row) or 1..8 (column, four-way) |
| &nbsp;&nbsp;`[45]` | core valid. Cores that do not exist in the mode must be 0. |

Each descriptor issues one output tile with one K wave. The hardware does
not check that extents are legal; the host plan must respect the limits
above. LOAD starts on the cycle after acceptance. A logical job that spans
several K tiles is a sequence of descriptors. The receiver adds the
partial outputs and treats an output as final when `res_final` is set. The
testbench does this; hardware accumulation is outstanding work.

### Core placement and operand storage

The host preloads local storage through two write ports while the fabric is
idle. Writing while busy is not supported. Each port has `NWR` lanes
(parameter, default 1; every field below is a per-lane vector).

- **A port** (`a_wr_en`, `a_wr_edge`, `a_wr_mcast`, `a_wr_row`, `a_wr_m[3:0]`,
  `a_wr_data`) stores activation `A[m][k]`. Edge 0 is the left edge (col 0)
  and edge 1 is the split edge (col 4). `row` is the physical row,
  `core_row0 + k`.
- **B port** (`b_wr_en`, `b_wr_edge`, `b_wr_mcast`, `b_wr_col`, `b_wr_k[2:0]`,
  `b_wr_data`) stores weight `B[k][n]`. Edge 0 is the top edge (row 0) and
  edge 1 is the split edge (row 4). `col` is the physical column,
  `core_col0 + n`.
- **Lane conflicts.** Lanes must not target the same word in one cycle.

| Mode | core q | physical rows × cols | A edge | B edge | max m |
|---|---|---|---|---|---|
| Combined | 0 | 0–7 × 0–7 | 0 | 0 | 16 |
| Row | 0 / 1 | 0–3 / 4–7 × 0–7 | 0 / 0 | 0 / 1 | 16 |
| Column | 0 / 1 | 0–7 × 0–3 / 4–7 | 0 / 1 | 0 / 0 | 8 |
| Four-way | q = 2·br + bc | block (br, bc) | bc | br | 8 |

- **Banking.** The A storage is 2 banks × 8 rows × 8 words (128 B). A word
  goes to bank `edge | m[3]`, address `m[2:0]`. A left-edge core with
  m > 8 therefore borrows the unused split-edge bank. The B storage is
  2 banks × 8 columns × 4 words (64 B). A word goes to bank `edge | k[2]`,
  address `k[1:0]`.
- **Same budget in both designs.** The fixed design has the same 192 B,
  used as 8 rows × 16 A words and 8 columns × 8 B words.
- **Multicast.** A lane with `*_mcast=1` is one source transfer
  delivered to address `m[2:0]` (A) or `k[1:0]` (B) in *both* banks. Use
  it for words two cores need at the same row/column: the two column-split
  cores share A, the two row-split cores share B, and four-way uses both.
  It is legal only for m < 8 or k < 4, which always holds in those modes.
  The fixed design ignores `*_mcast`. Without multicast, a column split
  sends A twice and a row split sends B twice.

### Results

`res_valid`/`res_ready` carry one beat with up to 16 lanes. Lane `L = ob*8 + c`
holds the token committed this step into physical row `ob*4+3`, column `c`.
Lanes 0–7 (row 3) are used only in row and four-way splits.

| Signal | Meaning |
|---|---|
| `res_lane_valid[L]` | lane carries an output (only meaningful with `res_valid`) |
| `res_data[L]` | signed INT32 partial sum |
| `res_m[L]`, `res_n[L]` | output coordinates `m_off + (t-(R-1)-lc)`, `n_off + lc`, from the step counter |
| `res_core[L]` | logical core |
| `res_final` | `k_last` of the job |

The checker confirms that each coordinate arrives exactly once, on the model's
cycle and lane. Coordinates are derived from the counter, so the hardware
carries no tags. With `TAG_CHECK=1` (simulation only), each PE also carries
the M-row tag. It asserts that the activation and partial-sum tags and valid
bits match at every MAC, and that each output's tag matches its coordinate.

### Status and counters

| Signal | Meaning |
|---|---|
| `busy` | high from the cycle after acceptance through the job's final enabled clock |
| `job_done` | one-cycle pulse after the final enabled clock, when the last result has transferred |
| `perf_cycles` | busy cycles of the current or last job, including stalls |
| `perf_steps` | enabled clocks of the current or last job |
| `step_o`, `phase_o`, `dbg_mac_fire[r*8+c]` | debug and observation |
| `in_stall` | input: the operand source is not ready for the next enabled clock |

**Timing.** Suppose a command is accepted at cycle E and there are no
stalls. Then the job uses `R + max(m+R+n-2)` enabled clocks, which is the
fixed model's `m+2R+n-2` per core, scored by the slowest core. The last
result transfers at E + that count. The next command can be accepted on the
following cycle, so each descriptor costs 1 extra cycle.

## Verification

Each case writes operands, issues jobs, and checks these properties against
the model:

- **Per enabled clock.**
  - The LOAD/EXEC phase is correct.
  - The 64-bit physical MAC bitmap equals the union of the model's
    `active_pes`, mapped to physical PEs.
  - The number of outputs equals the model's `partial_outputs`.
- **Per output.** The coordinate, value, lane, core, and final flag are
  correct, with no duplicates and no misses.
- **Per job.**
  - The enabled clocks equal the model's cycles.
  - `perf_cycles` equals the enabled clocks plus the observed
    backpressure and input-stall cycles.
  - Results stay stable while pending.
- **Per GEMM.** The K-tile partials sum to the exact Python matmul, and each
  C element is final exactly once.
- **Fixtures.** The handoff values (30/18/26/14, 22, 44/30/15, 256 MACs, 64
  finals) are asserted.
- **Tail trace.** The combined tail trace also matches the `scripts/cli/simulate.py`
  JSONL file.

Stimulus opcodes (`tb/gen_vectors.py`, `OPCODES`) are:

- `1` case
- `2` one cycle of operand writes:
  `n` × {port, edge, row|col, m|k, data, mcast}, packed into lanes
- `3` job
- `4` mode request (held in the background)
- `5` wait idle
- `6` ready pattern
- `7` ready low at beat
- `8` input-stall pattern
- `9` input stall at step
- `11` marker
- `12` idle cycles
- `13` wait for mode ready
- `15` operand-link idle cycles (models links slower than 1 word/cycle)
- `0` end

Ready patterns (opcode 6), by `kind`:

- `0`: always ready.
- `1`: random (LFSR).
- `2`: every `param` cycles.
- `3`: word-rate sink, `param` words/cycle into a 16-word bucket. A beat
  is accepted only when the bucket holds all of its valid lanes.

## Performance study

[study/README.md](study/README.md) measures when the configurable fabric beats
the fixed array once operand loading and result draining are counted. It
sweeps multicast and port rates, and replays GEMM sequences against the
Python scheduler. Run it with `python3 rtl/study/run_study.py`.

## Vivado

```bash
vivado -mode batch -source rtl/vivado/build.tcl -tclargs config xc7a100tcsg324-1 5.0 rtl/vivado/runs/one
python3 rtl/vivado/sweep.py --part xc7a100tcsg324-1 --periods 10 8 6 5 4.5 4 3.5
```

- **Flow.** Both designs synthesize `ss_synth_top`, a harness with every port
  registered, out of context, with identical constraints and flow:
  synth → opt → place → phys_opt → route.
- **Reports.** Each run writes timing summary, utilization, `check_timing`,
  the 10 worst paths, DRC, and `summary.txt`. The summary records the tool,
  part, period, WNS, WHS, TNS, unconstrained paths, LUT/LUTRAM/FF/DSP/BRAM
  counts, and the worst path's start, end, and cells.
- **Sweep.** `sweep.py` tabulates every run and the fastest period that meets
  timing. It also labels whether the worst path crosses mode routing
  (`mode_q`), operand steering, stall/handshake logic, or compute.
- **Not a working interface.** The harness registers `res_ready` too, so it
  is a timing vehicle, not a functional ready/valid wrapper.
