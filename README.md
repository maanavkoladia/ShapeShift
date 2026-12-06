# ShapeShift

ShapeShift studies how matrix multiplication shapes affect systolic-array performance and whether
partitioning a fixed compute budget improves completion time.

## Team 17 final submission

The [final submission folder](final%20submission/) contains the three files for submission.

| Deliverable | File |
| --- | --- |
| Presentation recording | [team_17_video.mp4](final%20submission/team_17_video.mp4) |
| Presentation slides | [team_17_slides.pdf](final%20submission/team_17_slides.pdf) |
| Final report | [team_17_report.pdf](final%20submission/team_17_report.pdf) |

The [editable PowerPoint](presentation/ShapeShift_UT_Final_Talk.pptx) includes speaker notes. The [rehearsal script](presentation/script.md) is the same narration in text. The [LaTeX source and Overleaf bundle](report/) are separate from the submission PDFs.

## Project studies

1. **A cycle-by-cycle, register-level simulator** of a stationary-RHS (weight-stationary) systolic
   array (`systolic/model.py`). It supplies the measured wave timing used by both phases.
2. **The Phase 1 study on a 64×64 array** (`experiments/*.py` → `results/`). This is the first fixed
   baseline, characterized with about 50k GEMMs.
3. **The 128×128 data-collection study** (`experiments/study128/` → `results_study128/`). It covers a
   128×128 baseline with an exhaustive M,N grid, a wave-length sweep, square array sizes, equal-PE
   rectangular arrays, and two explicit buffer policies.

4. **The Phase 2 fabric simulator and mode mapper** (`systolic/fabric.py`, `systolic/mapper.py`).
   A simulated 128×128 fabric runs as one array, two rectangular arrays, or four 64×64 arrays.
   [Phase 2 work log and results](docs/fabric.md) covers the design, commands, and benchmark.
5. **The offline model scheduler** (`systolic/scheduler.py`). It profiles a known layer sequence
   and picks a minimum-cycle path through the PE partitions, including switching costs.
   [Scheduler design and benchmarks](docs/scheduler.md) covers custom workload input and evaluation.
6. **The ResNet-50 and learned-mapping evaluation** compares exact scheduling, the existing mapper,
   and a small neural cost predictor on complete batch-1 and batch-8 ResNet GEMM traces.
   [CNN and learned-mapping results](docs/cnn_mapping.md) covers the workload and reproduction.
7. **The frozen-model evaluation** compares the learned shortlist with an equal-budget heuristic
   on VGG-16 and a new decoder configuration. [Generalization results](docs/generalization.md)
   includes the execution savings, profiling time, and schedule-quality figures.
8. **The performance follow-up** reduces exact solver overhead, evaluates cached decode schedules,
   and tests multicast operand service. [Performance work log](docs/performance.md) covers the changes
   and benchmarks.
9. **The matched memory evaluation** compares fixed and scheduled modes with separate backing
   memory and on-chip service. [Memory experiments](docs/memory_experiments.md) covers the buffer
   budgets, policies, and routing-cost sensitivity.
10. **The serving stress replay** tests cached schedules on long prefill, growing decode, and
    mixed context batches. [Replay benchmarks](docs/replay.md) covers planning overhead,
    stronger memory stress, and what an RTL prototype could verify.
11. **The partition and scaling study** tests a richer grid at the same PE count, tunes wave
    length for both architectures, and compares fixed and adaptive execution at two array
    sizes. [Partition study and report evidence](docs/partition_study.md).
12. **The 64-PE RTL prototype** compares fixed and configurable arrays in functional simulation.
    The operand delivery study measures loading, computation, and result backpressure together.
    [RTL regression](rtl/RESULTS.md) and [RTL experiments](rtl/study/README.md).
13. **The final scheduling study** checks an analytical cost model against saved RTL measurements,
    measures host planning overhead, and models two hardware extensions. The planning experiment
    uses a separate 128×128 software fabric. [Methods and reproduction](docs/next_steps_experiments.md)
    and [results](results_next_steps/analysis.md).

> Read [`docs/architecture.md`](docs/architecture.md) before interpreting any number. Agents and
> contributors should also read [`CLAUDE.md`](CLAUDE.md) for the hard rules: never edit the simulator,
> never edit prior results, and never call array-boundary words DRAM traffic.

---

## Contents

- [1. The simulator](#1-the-simulator)
- [2. Phase 1: 64×64 study](#2-phase-1-6464-study)
- [3. The 128×128 study](#3-the-128128-study)
  - [3.1 Configurations and buffer policies](#31-configurations-and-buffer-policies)
  - [3.2 Workloads](#32-workloads)
  - [3.3 Measurement method: exact wave memoization](#33-measurement-method-exact-wave-memoization)
  - [3.4 Metrics: direct counters vs. derived quantities](#34-metrics-direct-counters-vs-derived-quantities)
  - [3.5 Validation](#35-validation)
  - [3.6 Results](#36-results)
  - [3.7 Assumptions that limit the conclusions](#37-assumptions-that-limit-the-conclusions)
  - [3.8 Output files](#38-output-files)
  - [3.9 Reproducing the study](#39-reproducing-the-study)
- [4. Repository layout](#4-repository-layout)

---

## 1. The simulator

Python 3.10+, standard library only. The default array is 64×64 (4,096 PEs). Any rectangular
`rows × cols` array and any positive `wave_rows` can be configured.

### Dataflow

The GEMM is C[M,N] = A[M,K] · B[K,N]. The right-hand operand B is **stationary**: PE (r,c) holds
B[k0+r, n0+c]. The axes map as follows:

| GEMM axis | Hardware role | Waste it can cause |
|---|---|---|
| **K** | physical **rows** (tile depth ≤ R) | rows idle when the K tile is shallower than R |
| **N** | physical **columns** (tile width ≤ C) | columns idle when the N tile is narrower than C |
| **M** | **time**: rows of A stream through in *waves* of ≤ `wave_rows` | preload and fill/drain not amortized when the wave is short |

Each PE has a stationary weight register, an activation output register, and a partial-sum output
register. Activations move right one PE per clock and partial sums move down one PE per clock. Tokens
carry M-row tags, so the model can detect misrouting, duplicates, and missing outputs. Every clock
reads only the old registers and commits all new registers together.

### Schedule

The loop order is **N tile → M wave → K tile**, and execution is strictly serial. Each wave:

1. **Preloads** an R×C weight tile through the top edge in R clocks, including padded rows.
2. **Executes** with skewed A injection at the left edge and zero partial sums at the top. Outputs exit
   the bottom row. Rows beyond the active K depth do not compute, but they still forward partial sums.
   Completion is detected by receiving every tagged output; the model does not use a formula for it.

Weights are reloaded for every wave. There is no shadow weight bank, no overlap between waves, and no
early exit for short K tiles. For reference, the architecture document derives the wave duration
independently as `m + 2R + n − 2` clocks. The simulator does not use this formula, and
`verify_model.py` checks the simulator against it.

### Running a single GEMM

```bash
python3 simulate.py --m 128 --k 64 --n 64 --output results/example.json
python3 simulate.py --m 3 --k 5 --n 3 --rows 2 --cols 2 --wave-rows 2 \
    --trace results/cycles.jsonl --detailed-trace --output results/small.json
```

Output reports cycles, useful MACs, overall and execution-only utilization, array-boundary word
counts, and the MAC count of every PE. Each trace line is one clock. No clock frequency is assumed
unless `--clock-mhz` is passed.

### Python API and numeric mode

```python
from systolic import Config, Gemm, Simulator

result = Simulator(Config(rows=2, cols=2, wave_rows=2)).run(
    Gemm(m=2, k=3, n=2),
    a=[[1, 2, 3], [4, 5, 6]],
    b=[[7, 8], [9, 10], [11, 12]],
)
print(result["output"])  # [[58, 64], [139, 154]]
print(result["summary"])
```

With matrices, the model computes exact integer results. Without them, it runs **shape-only** mode:
identical token movement and timing with dummy payloads. Both modes produce the same timing, which
`verify_model.py` checks.

### Audit

`python3 verify_model.py` runs a focused correctness audit: exact numeric outputs, an independent
timing derivation, per-cycle legal MAC locations, per-PE counts, and token invariants on degenerate
and rectangular arrays. The captured result is in `docs/verification.txt`.

---

## 2. Phase 1: 64×64 study

`experiments/run_gemm_sweep.py` → `results/`. This study uses a fixed 64×64 array with
wave_rows = 128 and 50,071 unique GEMMs: an exhaustive M,N = 1..128 grid at K = 64/256/768, plus
square, skinny, wide, irregular, and DNN-like categories. Main outcomes: mean utilization 16.08%,
capacity-weighted 19.80%, and a best case of 40.25% for full (128,64,64) waves. Details are in
[`results/analysis.md`](results/analysis.md) and [`experiments/README.md`](experiments/README.md).
These results are frozen. The 128×128 study does not modify or rerun them; it only cross-checks them
read-only (§3.5).

---

## 3. The 128×128 study

### Goals

- Characterize a fixed **128×128** array at the default **wave_rows = 128** over every M,N pair from
  1 to 256 at K = 128, plus controlled and illustrative workload families.
- Measure how results change with **wave length**, **array size**, and **array aspect ratio** at equal PE
  count, under two explicitly stated **buffer policies**.
- Break lost capacity into measured mechanisms, attribute utilization drops to M, K, or N, and list
  candidate inputs for a future scheduler. The study does not build that scheduler or claim thresholds.

### 3.1 Configurations and buffer policies

Defined in `experiments/study128/configs.py`. Notation is **rows×cols, w = wave_rows**. There are
18 distinct configurations:

| Study | Configurations | What changes |
|---|---|---|
| Baseline | 128×128, w=128 | — |
| Wave-length sweep | 128×128, w ∈ {32, 64, 128, 256, 512, 1024} | wave length only |
| Square sizes, **fixed wave** | 16², 32², 64², 128², 256², all w=128 | array dimensions only |
| Square sizes, **fixed buffer** | 16² w=1024, 32² w=512, 64² w=256, 128² w=128, 256² w=64 | dimensions; w adapts to the budget |
| Equal-PE rectangles, **fixed wave** | 64×256, 128×128, 256×64, all w=128 | aspect ratio only (16,384 PEs each) |
| Equal-PE rectangles, **fixed buffer** | 64×256 w=64, 128×128 w=128, 256×64 w=64 | aspect ratio; w adapts |

Size comparisons and equal-PE comparisons are kept separate. Arrays of different sizes have different
PE counts, so they are always compared on **both** utilization and cycles.

**Buffer requirements.** These follow `docs/architecture.md`. They are capacities the schedule
requires, not simulated SRAMs:

- A-input (nonstationary operand) buffer ≥ `wave_rows × R` words
- output accumulation buffer ≥ `wave_rows × C` words

A *word* is one A element or one output accumulator element. No bit width, banking, porting, or
double buffering is assumed.

**Fixed-buffer policy.** The A-input budget is 16,384 words and the output budget is 16,384 words,
exactly what the 128×128, w=128 baseline needs. Each array gets the longest wave that fits both:
`wave_rows = min(16384 // R, 16384 // C)`. Both rectangles end up at w = 64 because their long side
sets one of the two requirements.

### 3.2 Workloads

Defined in `experiments/study128/workloads.py`. Shapes are deduplicated by (M,K,N). A shape can belong
to several categories, recorded as `;`-separated metadata.

**Baseline set (128×128, w=128): 66,628 unique GEMMs.**

| Category | Definition |
|---|---|
| `mn_grid` | **every** M,N ∈ 1..256 at K = 128: 65,536 points, no interpolation |
| `square` | M = N ∈ {1, 2, 4, …, 127, 128, 129, …, 2048} (24 values) × K ∈ {64, 128, 256, 512, 1024} |
| `skinny` / `wide` | M ∈ {512, 1024, 2048} with N ∈ {1, 8, 16, 32, 64, 96, 128}, and the matched transpose; K ∈ {128, 512, 1024} |
| `irregular` | 17×17 M×N product of non-aligned values (7, 13, 27, …, 385, 500), K ∈ {100, 300} |
| `dnn_illustrative` | BERT-base-like, ViT-B/16-like, and ResNet-50-like (im2col) layer GEMMs |
| `small_batch_inference` | M ∈ {1, 2, 4, 8, 16, 32, 128} × 9 projection (K,N) pairs |
| `long_prompt` | M ∈ {512, 1024, 2048, 4096} × the same projections |
| `large_feature` | projections with K or N ≥ 8192 (LLaMA-2-70B-like 8192 / 28672) at all those M |
| `m_axis_ctx{128,512}` | vary M over 1…1025 and 1536/2047/2048/2049, with K = N = 128 or 512 |
| `k_axis_ctx{128,512}`, `n_axis_ctx{128,512}` | vary K or N over 1, 2, 4, 8, 16, 32, 63/64/65, 96, 127/128/129, 192, 255/256/257, 383/384/385, 511/512/513, 767/768/769, 1023/1024/1025 |
| `trace_case` | 7 representative cases that also get direct cycle traces |
| `comparison` | the 107-shape comparison set below, which runs on every configuration |

The projection pairs (K,N) are 768→3072, 3072→768, 1024→4096, 4096→4096, 4096→11008, 11008→4096,
8192→8192, 8192→28672, and 28672→8192.

**Comparison set (all 18 configurations): 107 unique GEMMs.** It contains squares 16…2048, one-axis
sweeps around 63/64/65, 127/128/129, 255/256/257, 511/512/513, and 1023/1024/1025 with the other axes
at 256, matched skinny/wide pairs, 7 irregular shapes, 17 DNN-illustrative layers, and LLaMA-7B-like
projections at M ∈ {1, 8, 32, 128, 512, 1024, 2048}.

**Labeling.** Every BERT, ViT, ResNet, or LLaMA name is *illustrative*. Its dimensions come from
published hyperparameters (hidden size, FFN width, head dimension, token count, or conv im2col), not
from traced kernels. Real frameworks may fuse, batch, or split these GEMMs differently.

### 3.3 Measurement method: exact wave memoization

The simulator clears all PE state at the start of each wave, runs waves serially, and in shape-only
mode depends only on the wave's (m_t, k_t, n_t). A GEMM's counters are therefore exactly the sum of its
waves' counters. The study does the following:

1. Enumerates each distinct wave shape that any requested GEMM needs on each configuration.
2. Runs each distinct wave **once, cycle by cycle**, through the unmodified
   `Simulator(Config(R, C, w)).run(Gemm(m_t, k_t, n_t))`. It stores the full summary and all R·C per-PE
   MAC counts in `waves/<config>.jsonl`.
3. Forms GEMM counters as integer-weighted sums of the measured wave counters. The weights are exact
   tile counts, such as ⌊K/R⌋ full K tiles plus one tail. Final outputs come only from the last K tile.

No cycle formula or analytical approximation is used anywhere. Two checks gate the memoization:

- **Precheck.** Before any memoized measurement, each configuration runs 4 uncached full GEMMs with M,
  K, and N tails. Every counter and every PE count must match the composed result. 72 out of 72 passed.
- **Full validation (§3.5).** Further direct full-GEMM checks are run on every configuration. The exact
  tile counting is also compared with the model's own loop enumeration.

Memoization is valid only for this model's serial, stateless, shape-only waves. It would be invalid
for overlapped waves, retained weights, memory stalls, or data-dependent behavior. Each cache is bound
to the simulator SHA-256 and to its configuration through `waves/<config>.identity.json`.

**Runtime.** 17,886 distinct waves took **101.6 minutes** on 4 cores. The baseline needed 16,827 of
them; each other configuration needed 50 to 80. Results were appended to disk one wave at a time, so the
sweep can resume after interruption. The full requested coverage was run, with no reduction.

### 3.4 Metrics: direct counters vs. derived quantities

**Direct model counters**, summed over waves:
`cycles` (end-to-end, including preload), `preload_cycles`, `execution_cycles` (including fill and
drain), `waves`, `useful_macs`, `weights_in` and `activations_in` (**array-boundary** input words, not
DRAM traffic), `partial_outputs` (one per K tile), `final_outputs`, and per-PE MAC counts (raw, per wave).

**Utilization** uses the original definition: `useful_macs / (R · C · cycles)`. It includes preload and
counts every physical PE, idle or not. Execution utilization uses execution cycles only. A set is
summarized two ways: as an unweighted mean, and as a **capacity-weighted** value, ΣMACs / Σ(R·C·cycles).

**Derived metrics** are each a stated function of measured counters:

| Column | Definition |
|---|---|
| `capacity_pe_cycles` | R · C · cycles |
| `cap_useful_macs` | measured MACs |
| `cap_preload_idle` | R · C · preload_cycles (the model performs no MACs while loading) |
| `cap_spatial_unused_rows` | Σ over waves of (PEs in rows with zero MACs in that wave) × wave execution cycles: rows past the K depth, which only forward sums |
| `cap_spatial_unused_cols` | Σ over waves of (zero-MAC PEs inside active rows) × wave execution cycles: columns past the N width |
| `cap_exec_temporal_idle` | Σ over waves of (active PEs × execution cycles − MACs): fill, drain, and forwarding cycles of the computing PEs |
| `mean_active_pes_per_cycle` | MACs / cycles (a temporal average, not an instantaneous sample) |
| `pes_ever_active`, `max_pe_macs`, `min_nonzero_pe_macs`, `max_pe_utilization` | from the composed whole-GEMM per-PE counts |
| `a_buffer_words_required`, `out_buffer_words_required` | w·R and w·C |
| `m_waves`, `k_tiles`, `n_tiles`, `m_tail`, `k_tail`, `n_tail` | integer tiling descriptors |

The five `cap_*` terms add up **exactly** to `capacity_pe_cycles`, and this is checked on every row.
Unused rows map to K, unused columns to N, and preload plus fill/drain to M (stream length per wave).

### 3.5 Validation

`experiments/study128/validate.py` → `validation/validation_report.json`. **Status: PASS, 0 failures.**

| Check | Scope | Result |
|---|---|---|
| Coverage | every config's CSV equals its workload definition exactly; baseline grid has all 65,536 (M,N) points | pass |
| Uniqueness | no duplicate (M,K,N) in any config | pass |
| MAC and output conservation | `useful_macs = MKN`, `final_outputs = MN`, `partial_outputs = MN·⌈K/R⌉` | pass, all 68,447 rows |
| Boundary-word conservation | `weights_in = KN·⌈M/w⌉`, `activations_in = MK·⌈N/C⌉` | pass |
| Timing structure | `cycles = preload + execution`, `preload = R·waves`, `waves = ⌈M/w⌉⌈K/R⌉⌈N/C⌉` | pass |
| Utilization bounds | 0 < util ≤ exec util ≤ 1; util = MACs/(R·C·cycles) to 1e-12; max per-PE util ≤ 1 | pass |
| Capacity closure | the five `cap_*` terms add up to R·C·cycles and are all ≥ 0 | pass |
| Raw per-PE integrity | every stored wave: R·C counts, sum = MACs, each ≤ cycles, nonzero region exactly k_t × n_t, each active PE does exactly m_t MACs, config/shape match | pass, all 18,084 wave records |
| Tile counting | exact multiset counting equals the model's own N→M→K loop enumeration for all 107 comparison shapes on all 18 configs | pass |
| **Cached vs. direct** | uncached full-GEMM runs vs. memoized composition, **all counters and every PE count**. 4 shapes per config with tails on every axis, plus 6 more on the baseline, including (197,768,768) and (12544,147,64) | **78/78 pass across 18/18 configs** |
| Precheck (gating) | 4 uncached GEMMs per config before any memoized measuring | 72/72 pass |
| Direct traces | 7 traced cases: direct counters and per-PE maps vs. cached; trace length = cycles | 7/7 pass |
| Prior 64×64 cross-check (read-only) | 28 shapes shared with `results/gemm_utilization_64x64.csv`; all 9 integer counters | 0 mismatches |
| Hashes | simulator SHA-256 and every CSV SHA-256 match `manifest.json` | pass |
| Model audit | `verify_model.py` (numeric outputs, timing, MAC locations) | pass |

### 3.6 Results

**Coverage: COMPLETE.** 18 configurations, **66,628 unique GEMM shapes** (all on the baseline; 107 of
them run on every config), and **68,447 GEMM×config rows**. The full analysis, with every table, is in
[`results_study128/analysis.md`](results_study128/analysis.md).

#### Baseline: 128×128, w = 128

| Statistic | Value |
|---|---:|
| Unweighted mean utilization, all 66,628 GEMMs | **11.49%** |
| Capacity-weighted utilization, all GEMMs | **23.03%** |
| M,N grid (1..256 at K=128): mean / capacity-weighted | 11.49% / 13.48% |
| Best value | **25.10%**, shared by 122 GEMMs |

| Five worst (M,K,N) | Util % | Cycles | | Five best (M,K,N) | Util % | Cycles |
|---|---:|---:|---|---|---:|---:|
| (1, 64, 1) | 0.0015 | 256 | | (128, 128, 128) | 25.098 | 510 |
| (1, 128, 1) | 0.0031 | 256 | | (128, 128, 256) | 25.098 | 1,020 |
| (1, 256, 1) | 0.0031 | 512 | | (128, 128, 384) | 25.098 | 1,530 |
| (1, 512, 1) | 0.0031 | 1,024 | | (128, 128, 512) | 25.098 | 2,040 |
| (1, 1024, 1) | 0.0031 | 2,048 | | (128, 128, 768) | 25.098 | 3,060 |

The "best" list is ordered by (M,K,N) among 122 exact ties. Every tied case consists only of full
(128,128,128) waves.

**Why the ceiling is 25.1%.** One aligned wave takes 510 cycles: 128 preload cycles plus 382 execution
cycles. Its capacity splits into 25.1% useful, 25.1% weight loading, and 49.8% fill/drain. The cycle
trace shows that at most 12,288 of the 16,384 PEs (75%) are ever busy in the same clock, because the
skewed wavefront never covers the whole array when m = R. This ceiling comes from the model's serial
schedule, not from shape alone (see §3.7).

**Where it does well and poorly (M,N grid, K = 128):**

| Region | Mean util | Main loss |
|---|---:|---|
| M ≤ 32, N ≤ 32 | 0.72% | columns idle (48%) and preload (45%) |
| M ≤ 32, N 97–128 | 3.73% | fill/drain (55%): the stream is too short |
| M 97–128, N ≤ 32 | 3.73% | columns idle (58%) |
| M 97–128, N 97–128 | **20.59%** | fill/drain (44%) plus preload (27%) |
| M 129–160, N 97–128 | 14.45% | an extra short M wave |
| M 97–128, N 129–160 | 14.45% | an extra thin N tile (columns idle 25%) |

The largest loss per grid point is fill/drain at 44,800 points (M), idle columns at 16,570 (N), and
preload at 4,166 (M). Row idleness is zero everywhere in the grid, because K = 128 fills every row.
Among categories, long-prompt GEMMs (M ≥ 512, aligned projections) sit at 25.10%, small-batch
inference averages 5.8%, and decode-like M = 1 projections sit at 0.26%.

#### Which axis causes each drop (one-axis sweeps; the other axes fixed at 128 or 512)

| Step | M varies | K varies | N varies |
|---|---|---|---|
| 128 → 129 | 25.10 → 14.45% (preload + fill/drain of a 1-row wave) | 25.10 → **12.65%** (127 idle rows) | 25.10 → 14.45% (127 idle columns) |
| 256 → 257 | → 18.32% | → 16.80% | → 18.32% |
| 512 → 513 | → 21.17% | → 20.12% | → 21.17% |
| 1024 → 1025 | → 22.97% | → 22.33% | → 22.97% |

These results are identical for context 128 and context 512.

- **M** is temporal. It never idles rows or columns; it decides how well preload and fill/drain are
  amortized. Utilization dips just past every multiple of 128, and the dip shrinks as more full waves
  absorb it (M = 2049: 23.98%).
- **K** is spatial in rows, and its tails are the **most expensive**. A 1-deep K tile still runs a
  wave of length m + R + n_t − 2 and drains through all 128 rows: K = 129 takes 1,020 cycles, against
  893 for N = 129.
- **N** is spatial in columns. A thin N tile shortens its own wave, so it is cheaper than the
  equivalent K tail.

Plots: [`axis_boundary_M`](results_study128/plots/axis_boundary_M_128x128.png),
[`axis_boundary_K`](results_study128/plots/axis_boundary_K_128x128.png),
[`axis_boundary_N`](results_study128/plots/axis_boundary_N_128x128.png), and
[`neighbourhoods`](results_study128/plots/axis_boundary_neighbourhoods_128x128.png).

#### Wave length (128×128, comparison set)

| wave_rows | A + output buffer (words each) | Weighted util | Weighted util, M ≥ 1024 | Geomean cycles vs. w=128 |
|---:|---:|---:|---:|---:|
| 32 | 4,096 | 7.61% | 7.71% | 2.545× |
| 64 | 8,192 | 13.84% | 14.32% | 1.537× |
| **128** | **16,384** | **23.44%** | **25.04%** | **1.000×** |
| 256 | 32,768 | 35.22% | 40.03% | 0.745× |
| 512 | 65,536 | 46.94% | 57.12% | 0.676× |
| 1024 | 131,072 | 54.79% | 72.63% | 0.644× |

- Longer waves help **only GEMMs with M > w**. 38 of the 107 shapes, all with M ≤ 128, are unchanged
  at every w ≥ 128. Decode-like M = 1 or 32 projections get nothing from bigger buffers.
- For long-M work the gain is large. (2048, 4096, 4096) goes from 25.1% to 72.8% between w = 128 and
  w = 1024 (8.36M → 2.88M cycles), but that costs 8× the A-input and output buffer.
- Returns diminish. 8× the buffer cuts geomean cycles to 0.644×. Shrinking to w = 32 costs 2.5×.

#### Square array sizes: fixed wave vs. fixed buffer (comparison set, Σ over 107 GEMMs)

| Array | PEs | Fixed wave (w=128): weighted util / Σcycles | Fixed buffer: w, weighted util / Σcycles |
|---|---:|---|---|
| 16×16 | 256 | 71.8% / 2.26 G | w=1024: 91.0% / 1.78 G |
| 32×32 | 1,024 | 55.5% / 732 M | w=512: 78.3% / 519 M |
| 64×64 | 4,096 | 38.1% / 266 M | w=256: 52.3% / 194 M |
| 128×128 | 16,384 | 23.4% / 108 M | w=128: 23.4% / 108 M |
| 256×256 | 65,536 | 13.2% / **48.1 M** | w=64: 7.4% / 85.9 M |

- **Utilization and cycles move in opposite directions.** Smaller arrays are better utilized but
  much slower: 16×16 is the most efficient and takes 16.5–20.9× the Σcycles of 128×128, depending on the policy.
- **The buffer policy changes the conclusion for large arrays.** With a fixed wave, 256×256 is the
  fastest (48 M cycles). With a fixed buffer, w = 64 raises its total to 85.9 M cycles, or 1.79×
  its own fixed-wave result. It still completes the comparison set in fewer cycles than 128×128
  at 108 M cycles and uses four times as many PEs.

#### Equal-PE rectangles (16,384 PEs)

| Policy | 64×256 | 128×128 | 256×64 | Ties |
|---|---|---|---|---:|
| Fixed wave (all w=128): sole wins / weighted util | 21 / 23.42% | 11 / 23.44% | 10 / 16.94% | 65 |
| Fixed buffer (w = 64 / 128 / 64): sole wins / weighted util | 13 / 13.83% | **75 / 23.44%** | **0** / 9.66% | 19 |

All ties are between 64×256 and 128×128. With equal PE counts, lower cycles and higher utilization
pick the same winner.

- **Mechanism.** Each wave's measured length includes R twice (preload, then drain through every row)
  but n_t only once, so rows are the expensive dimension. 64×256 and 128×128 share 2R + C = 384, so they
  tie on **every** GEMM whose K and N are multiples of 256 (60/60). 256×64 has 2R + C = 576.
- **64×256 wins small or tail K.** (256, 64, 256): 1,020 vs. 2,040 vs. 5,616 cycles. (3136, 64, 256),
  a 1×1 conv: 12,686 vs. 25,372 vs. 69,944. It also wins tiny cubes.
- **256×64 wins only when N ≤ 64 and K > 128.** This holds for all 10 of its wins, e.g.
  (2048, 1024, 8): 41,344 vs. 49,920 for 128×128, and (12544, 147, 64): 68,796 vs. 87,416.
- **128×128 wins N in 65–128** and other moderate, non-256-aligned shapes, e.g. (784, 1152, 128):
  31,122 vs. 46,116 and 48,020.
- **Under the fixed buffer**, both rectangles halve their wave length, and 128×128 dominates. 64×256
  keeps only small-K shapes (K ≤ 77) and (129,129,129).
- No single shape wins everywhere. These are serial, monolithic-array results, not evidence about
  concurrent subarrays.

#### Candidate scheduler inputs (no scheduler built, no thresholds claimed)

Per wave: spatial occupancy k_t/R and n_t/C, including the K and N tails. Stream length m_t relative
to the fixed per-wave cost (R preload, R + n_t − 2 fill/drain). Tail class: K tails cost more than N
tails, and M tails cost amortization. Per GEMM: the K:N aspect ratio, which predicts the equal-PE
winner; the buffer budget, which sets w; and the fraction of waves that are tails. All of these are
CSV columns (`k_tail`, `n_tail`, `m_tail`, `*_tiles`, `cap_*`).

#### Figures (`results_study128/plots/`)

| Figure | Shows |
|---|---|
| `heatmap_mn_util_cycles_128x128_K128.png` | complete 256×256 M,N utilization and cycles heatmaps |
| `heatmap_mn_capacity_components_128x128_K128.png` | each loss component across the grid |
| `wave_length_sensitivity_128x128.png`, `wave_length_by_M_bucket_128x128.png` | utilization and cycles vs. w |
| `array_size_comparison_square.png`, `array_size_policy_aggregate.png` | square sizes under both policies, utilization and cycles |
| `equal_pe_rectangular_comparison.png` | 64×256 / 128×128 / 256×64, utilization and relative cycles, both policies |
| `axis_boundary_{M,K,N}_128x128.png`, `axis_boundary_neighbourhoods_128x128.png` | separate M, K, and N boundary sweeps with stacked capacity breakdown |
| `capacity_breakdown_128x128.png`, `capacity_breakdown_configs_*.png` | measured capacity breakdown per shape and across arrays |
| `pe_activity_maps_128x128.png` | per-PE utilization maps for the aligned, M/K/N-tail, skinny, small-M, and irregular cases |
| `cycle_traces_128x128.png` | cycle-by-cycle MACs/cycle with preload phases for the same 7 cases |

### 3.7 Assumptions that limit the conclusions

- **Ideal memory service.** A, B, and outputs are always available at the array edge. There is no DRAM
  latency or bandwidth limit and no SRAM bank conflicts. Buffer sizes are requirements, not simulated
  structures.
- **Serial waves.** Weight preload is not double-buffered, and one wave's drain never overlaps the next
  wave's preload or fill. This sets much of the baseline's ceiling. An overlapped design would be faster
  and could rank configurations differently, especially large arrays and small M.
- **Weights are reloaded every wave.** They are not retained across M waves of the same (K,N) tile.
- **No reconfiguration cost** is modeled. Each configuration is a separate fixed array.
- **No subarray concurrency.** Equal-PE comparisons are between monolithic arrays running one wave at
  a time, not partitioned arrays running independent work side by side.
- **Outputs always drain through the full array height.**
- Execution is dense and shape-only. There is no sparsity, no precision-dependent timing, and no clock
  frequency, so every latency is in cycles. Category means depend on which shapes were chosen; they are
  not a production workload distribution.

### 3.8 Output files

All under `results_study128/`:

| Path | Contents |
|---|---|
| `manifest.json` | completeness status, simulator SHA-256, all 18 configs with buffer requirements and studies, buffer-policy definition, workload counts, Python/numpy/platform, CSV and wave-cache SHA-256s, experiment-source SHA-256s |
| `csv/gemm_<config>.csv` | one row per (GEMM, config): direct counters plus derived metrics. `gemm_128x128_w128.csv` is the 66,628-row baseline |
| `derived/comparison_all_configs.csv` | the comparison set across all 18 configs, long form, with study membership |
| `derived/equal_pe_winners.csv` | per-shape cycles, utilization, and winner for both equal-PE policies |
| `waves/<config>.jsonl` | raw per-wave simulator summaries and per-PE MAC counts, as base64(zlib(uint32 LE, row-major R·C)) |
| `waves/<config>.identity.json` | binds each cache to the simulator hash and config |
| `traces/trace_<case>_*.jsonl` | cycle-by-cycle records: phase, wave, MACs, boundary words, outputs, active rows/cols |
| `traces/pe_counts_<case>.npy` | 128×128 per-PE MAC maps from direct runs |
| `traces/traces_index.json` | trace cases, with their direct-vs-cached check |
| `validation/precheck_cached_vs_direct.json` | the 72 gating checks |
| `validation/validation_report.json` | the full validation report (§3.5) |
| `analysis.md`, `summary.json` | the generated report and its headline statistics |
| `plots/*.png` | figures (listed in `plots/plots.txt`) |
| `run.log`, `compose.log`, `traces.log` | run logs |

### 3.9 Reproducing the study

The system Python here has no pip, so the plotting dependencies go in a local venv:

```bash
python3 -m venv --without-pip .venv
curl -sSfL https://bootstrap.pypa.io/get-pip.py | .venv/bin/python
.venv/bin/python -m pip install -r experiments/requirements.txt   # numpy, matplotlib

.venv/bin/python experiments/study128/run_study.py          # precheck, measure waves (resumable), CSVs, manifest
.venv/bin/python experiments/study128/traces.py             # direct traces and per-PE maps (after the sweep)
.venv/bin/python experiments/study128/validate.py           # validation report (exit code 1 on any failure)
.venv/bin/python experiments/study128/analyze.py            # analysis.md, summary.json, derived/*.csv
.venv/bin/python experiments/study128/plots.py              # plots/*.png
```

- `run_study.py --compose-only` rebuilds the CSVs from cached waves without measuring anything.
  `--max-minutes N` stops cleanly with a resumable partial cache and a manifest marked `partial`.
- Don't run two scripts that load the same wave cache at once. The loader truncates a partial trailing
  line, which assumes nothing else is still writing.
- If the simulator changes, its hash no longer matches the cache identity files, and the run refuses
  to proceed. Use a new output directory.

---

## 4. Repository layout

| Location | Contents |
| --- | --- |
| [final submission/](final%20submission/) | Final Team 17 report, slide PDF, and video |
| [report/](report/) | Report source, figures, and Overleaf ZIP |
| [presentation/](presentation/) | Final editable deck, script, and build tools |
| [presentation/archive/](presentation/archive/) | Earlier deck exports and standalone diagram drafts |
| [docs/course/](docs/course/) | Original proposal, phase-one update, and course report template |
| [systolic/](systolic/) | Reference simulator, partitionable fabric model, scheduler, and cost models |
| [rtl/](rtl/) | SystemVerilog prototype, model-checked testbench, and RTL experiments |
| [experiments/](experiments/), `results/`, and `results_*/` | Study code, saved measurements, and manifests |

The root-level simulation, benchmark, analysis, and verification commands keep their existing paths because the study scripts and saved manifests reference them.

```
systolic/model.py            simulator (source of truth; do not modify)
simulate.py                  single-GEMM CLI with streaming traces
verify_model.py              focused model audit
docs/architecture.md         hardware contract, timing derivation, limits, sources
docs/verification.txt        captured audit output
experiments/*.py             Phase 1 64x64 harness (frozen)
results/                     Phase 1 64x64 results (frozen)
experiments/study128/        128x128 study: configs, workloads, waves, run_study, traces,
                             validate, analyze, plots
results_study128/            128x128 study outputs
systolic/fabric.py           Phase 2 scheduling, parallel timing, and numeric output assembly
systolic/mapper.py           calibration-based mode selection
simulate_fabric.py           inspect or select a single GEMM plan
verify_fabric.py             Phase 2 correctness and timing checks
benchmark_fabric.py          matched-resource benchmark and held-out evaluation
results_fabric/              per-plan measurements and comparison results
docs/fabric.md               Phase 2 design and work log
systolic/scheduler.py        offline sequence scheduling with persistent partition state
schedule_model.py           schedule an ordered GEMM list or illustrative Transformer
verify_scheduler.py         exhaustive-search and schedule-accounting checks
benchmark_scheduler.py      prefill and decode sensitivity sweep
results_scheduler/          schedule comparisons, profiles, and reference traces
docs/scheduler.md           scheduler design, evaluation, and work log
CLAUDE.md                    rules and commands for agents and contributors
```

### Sources

- Lym and Erez, *FlexSA* (2020), https://arxiv.org/abs/2004.13027, motivates the stationary operand,
  K/N spatial tiling, bounded M waves, and flexible subarrays.
- Google Cloud TPU system architecture is an industrial precedent for preloaded weights and systolic
  accumulation. No claim is made that this model's timing matches a TPU.
