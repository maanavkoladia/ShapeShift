# ShapeShift 128×128 data-collection study

**Dataset status: COMPLETE.** Configurations: **18**. Unique GEMM shapes: **66,628** (all are on the baseline; 107 of them form the comparison set that runs on every configuration). GEMM×configuration rows: **68,447**.
Validation: **PASS**. See `validation/validation_report.json`.

## 1. Method and provenance

- Source of truth: the unmodified `systolic/model.py` (SHA-256 `3ab1900c038dd794d325341bce476b7b676b7694c10b50298744791d6023e373`). C[M,N] = A[M,K]·B[K,N] on a stationary-RHS array. **K maps to physical rows, N to physical columns, and M streams through time in waves of at most `wave_rows`.** Loop order is N tile → M wave → K tile. Each wave preloads R rows of weights and then executes serially with fill and drain. There is no overlap between waves.
- Each distinct wave shape (m_t, k_t, n_t) of every GEMM on every configuration was run cycle by cycle through `Simulator(Config(rows, cols, wave_rows)).run(Gemm(...))`. GEMM counters are exact sums of the measured wave counters, weighted by the integer tile counts. No analytical timing was substituted. Before any memoized measurement, each configuration had to pass uncached full-GEMM prechecks (`validation/precheck_cached_vs_direct.json`). Further direct checks on every configuration appear in the validation report.
- **Utilization** (the original definition) = useful MACs / (R·C·total cycles). It includes preload and counts every physical PE. Fractions are reported in %. *Capacity-weighted* means ΣMACs / Σcapacity over a set.
- `weights_in` / `activations_in` count words that cross the **array boundary**. They are not DRAM traffic, and no memory system is modeled.
- Workloads labelled BERT/ViT/ResNet/LLaMA-like are **illustrative**. Their shapes come from published layer hyperparameters, not traced kernels.

### Directly reported model counters vs. derived metrics

Direct counters (summed over waves): `cycles`, `preload_cycles`, `execution_cycles`, `waves`, `useful_macs`, `weights_in`, `activations_in`, `partial_outputs`, `final_outputs`, and per-PE MAC counts (raw, per wave, in `waves/*.jsonl`).

Derived metrics (each a stated function of the measured counters):

- `capacity_pe_cycles` = R·C·cycles.
- Capacity breakdown, summed over waves, using each wave's raw per-PE counters. The five terms add up exactly to the capacity (this is checked for every row):
  - `cap_useful_macs`: measured MACs.
  - `cap_preload_idle` = R·C·preload_cycles. The model performs no MACs during weight loading.
  - `cap_spatial_unused_rows` = (PEs in rows with zero MACs in that wave) × wave execution cycles. These rows lie past the active K depth and only forward partial sums.
  - `cap_spatial_unused_cols` = (zero-MAC PEs inside active rows) × wave execution cycles. These columns lie past the active N width.
  - `cap_exec_temporal_idle` = (active PEs × execution cycles) − MACs. These are fill, drain, and forwarding cycles of PEs that do compute in that wave.
- `mean_active_pes_per_cycle` = MACs/cycles. `pes_ever_active`, `max_pe_macs`, and `max_pe_utilization` come from the composed per-PE counts.
- `a_buffer_words_required` = wave_rows·R and `out_buffer_words_required` = wave_rows·C. These are the capacities required by the schedule, as stated in `docs/architecture.md`. They are not simulated SRAMs.
- `m_waves`, `k_tiles`, `n_tiles`, and the `*_tail` columns are integer tiling descriptors.

## 2. Baseline: fixed 128×128, wave_rows = 128

- Unweighted mean utilization over all 66,628 baseline GEMMs: **11.490%**.
- Capacity-weighted utilization (ΣMACs/Σcapacity): **23.033%**.
- Dense M,N grid (M,N = 1..256, K = 128; 65,536 points): mean **11.489%**, capacity-weighted **13.480%**.
- These means describe this experiment design, not a production workload mix. The dense grid dominates the unweighted mean.

### Five worst baseline GEMMs

| M | K | N | Util % | Cycles | Waves | MACs |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 64 | 1 | 0.0015 | 256 | 1 | 64 |
| 1 | 128 | 1 | 0.0031 | 256 | 1 | 128 |
| 1 | 256 | 1 | 0.0031 | 512 | 2 | 256 |
| 1 | 512 | 1 | 0.0031 | 1,024 | 4 | 512 |
| 1 | 1024 | 1 | 0.0031 | 2,048 | 8 | 1,024 |

### Five best baseline GEMMs

| M | K | N | Util % | Cycles | Waves | MACs |
|---|---:|---:|---:|---:|---:|---:|
| 128 | 128 | 128 | 25.0980 | 510 | 1 | 2,097,152 |
| 128 | 128 | 256 | 25.0980 | 1,020 | 2 | 4,194,304 |
| 128 | 128 | 384 | 25.0980 | 1,530 | 3 | 6,291,456 |
| 128 | 128 | 512 | 25.0980 | 2,040 | 4 | 8,388,608 |
| 128 | 128 | 768 | 25.0980 | 3,060 | 6 | 12,582,912 |

122 baseline GEMMs tie at the best value. Ties are broken by (M,K,N), so the list above is not a set of unique optima. Every tying case consists only of full (128,128,128) waves: in this model, a full wave is the most efficient unit, and K or N multiples of 128 repeat it.

### Categories (nonexclusive)

| Category | GEMMs | Mean % | Weighted % | Min % | Max % |
|---|---:|---:|---:|---:|---:|
| mn_grid | 65536 | 11.49 | 13.48 | 0.00 | 25.10 |
| square | 120 | 13.19 | 23.27 | 0.00 | 25.10 |
| skinny | 63 | 10.51 | 11.43 | 0.26 | 25.10 |
| wide | 63 | 10.51 | 11.43 | 0.26 | 25.10 |
| irregular | 578 | 9.26 | 12.08 | 0.11 | 19.53 |
| dnn_illustrative | 18 | 16.48 | 17.98 | 0.26 | 25.10 |
| small_batch_inference | 63 | 5.82 | 6.67 | 0.26 | 25.10 |
| long_prompt | 36 | 25.10 | 25.10 | 25.10 | 25.10 |
| large_feature | 55 | 12.83 | 23.52 | 0.26 | 25.10 |
| m_axis_ctx128 | 33 | 18.74 | 23.21 | 0.26 | 25.10 |
| k_axis_ctx128 | 29 | 17.26 | 21.26 | 0.20 | 25.10 |
| n_axis_ctx128 | 29 | 17.90 | 22.11 | 0.26 | 25.10 |
| m_axis_ctx512 | 33 | 18.74 | 23.21 | 0.26 | 25.10 |
| k_axis_ctx512 | 29 | 17.26 | 21.26 | 0.20 | 25.10 |
| n_axis_ctx512 | 29 | 17.90 | 22.11 | 0.26 | 25.10 |

### Where the 128×128 baseline does well and poorly (M,N grid, K = 128)

| Region | GEMMs | Mean util % | Preload % | Unused rows % | Unused cols % | Fill/drain % |
|---|---:|---:|---:|---:|---:|---:|
| M ≤ 32, N ≤ 32 | 1024 | 0.72 | 44.7 | 0.0 | 48.1 | 6.5 |
| M ≤ 32, N 97–128 | 1024 | 3.73 | 33.5 | 0.0 | 8.0 | 54.8 |
| M 97–128, N ≤ 32 | 1024 | 3.73 | 33.5 | 0.0 | 57.9 | 4.9 |
| M 97–128, N 97–128 | 1024 | 20.59 | 26.7 | 0.0 | 8.8 | 43.8 |
| M 129–160, N 97–128 | 1024 | 14.45 | 29.2 | 0.0 | 8.5 | 47.8 |
| M 97–128, N 129–160 | 1024 | 14.45 | 29.2 | 0.0 | 25.2 | 31.1 |
| M 225–256, N 225–256 | 1024 | 22.83 | 25.9 | 0.0 | 4.3 | 46.9 |

- **Best regime:** waves that fill all 128 columns (N a multiple of 128 or just below it) and use the full 128-row M wave. One aligned (128,128,128) wave reaches **25.10%**: 510 cycles, of which 128 are preload. Its capacity breaks down as 25.1% preload, 49.8% fill/drain, and 0% spatially unused. This ceiling comes from serial weight loading, the 128-row wave cap, and drain through the full array height.
- **Poor regimes:** (i) small N leaves columns idle, and longer M cannot recover them. (ii) Small M spends most of each wave on preload and fill/drain. (iii) Just past a multiple of 128 in N, a near-empty extra N tile pays full preload and drain costs. Just past a multiple of 128 in M, a near-empty extra wave does the same.

Largest non-useful capacity component, per M,N grid point:

| Dominant loss | Grid points | Axis implicated |
|---|---:|---:|
| fill/drain/forwarding idle | 44800 | M (short stream vs fill/drain) |
| unused columns (N) | 16570 | N (columns idle) |
| weight-loading idle | 4166 | M (per-wave preload not amortized) |

At K = 128, a K tile always fills every row. All row-idle capacity in the grid is therefore zero, and grid losses come only from M (preload amortization, fill/drain) and from N (columns).

## 3. Which axis causes each utilization drop (one-axis sweeps on the baseline)

Each sweep varies one axis while the other two stay fixed at 128 or 512, so the axis that moves causes any change. The capacity components show the mechanism. Δ is measured from the aligned value to the next point.

**M sweep (other axes = 128)**

| Step | Util before % | Util after % | Δ pp | Cycles | Loss that grew |
|---|---:|---:|---:|---:|---:|
| 128→129 | 25.10 | 14.45 | -10.65 | 510→893 | fill/drain/forwarding idle |
| 256→257 | 25.10 | 18.32 | -6.78 | 1,020→1,403 | fill/drain/forwarding idle |
| 512→513 | 25.10 | 21.17 | -3.93 | 2,040→2,423 | fill/drain/forwarding idle |
| 1024→1025 | 25.10 | 22.97 | -2.13 | 4,080→4,463 | fill/drain/forwarding idle |

**M sweep (other axes = 512)**

| Step | Util before % | Util after % | Δ pp | Cycles | Loss that grew |
|---|---:|---:|---:|---:|---:|
| 128→129 | 25.10 | 14.45 | -10.65 | 8,160→14,288 | fill/drain/forwarding idle |
| 256→257 | 25.10 | 18.32 | -6.78 | 16,320→22,448 | fill/drain/forwarding idle |
| 512→513 | 25.10 | 21.17 | -3.93 | 32,640→38,768 | fill/drain/forwarding idle |
| 1024→1025 | 25.10 | 22.97 | -2.13 | 65,280→71,408 | fill/drain/forwarding idle |

**K sweep (other axes = 128)**

| Step | Util before % | Util after % | Δ pp | Cycles | Loss that grew |
|---|---:|---:|---:|---:|---:|
| 128→129 | 25.10 | 12.65 | -12.45 | 510→1,020 | unused rows (K) |
| 256→257 | 25.10 | 16.80 | -8.30 | 1,020→1,530 | unused rows (K) |
| 512→513 | 25.10 | 20.12 | -4.98 | 2,040→2,550 | unused rows (K) |
| 1024→1025 | 25.10 | 22.33 | -2.77 | 4,080→4,590 | unused rows (K) |

**K sweep (other axes = 512)**

| Step | Util before % | Util after % | Δ pp | Cycles | Loss that grew |
|---|---:|---:|---:|---:|---:|
| 128→129 | 25.10 | 12.65 | -12.45 | 8,160→16,320 | unused rows (K) |
| 256→257 | 25.10 | 16.80 | -8.30 | 16,320→24,480 | unused rows (K) |
| 512→513 | 25.10 | 20.12 | -4.98 | 32,640→40,800 | unused rows (K) |
| 1024→1025 | 25.10 | 22.33 | -2.77 | 65,280→73,440 | unused rows (K) |

**N sweep (other axes = 128)**

| Step | Util before % | Util after % | Δ pp | Cycles | Loss that grew |
|---|---:|---:|---:|---:|---:|
| 128→129 | 25.10 | 14.45 | -10.65 | 510→893 | unused columns (N) |
| 256→257 | 25.10 | 18.32 | -6.78 | 1,020→1,403 | unused columns (N) |
| 512→513 | 25.10 | 21.17 | -3.93 | 2,040→2,423 | unused columns (N) |
| 1024→1025 | 25.10 | 22.97 | -2.13 | 4,080→4,463 | unused columns (N) |

**N sweep (other axes = 512)**

| Step | Util before % | Util after % | Δ pp | Cycles | Loss that grew |
|---|---:|---:|---:|---:|---:|
| 128→129 | 25.10 | 14.45 | -10.65 | 8,160→14,288 | unused columns (N) |
| 256→257 | 25.10 | 18.32 | -6.78 | 16,320→22,448 | unused columns (N) |
| 512→513 | 25.10 | 21.17 | -3.93 | 32,640→38,768 | unused columns (N) |
| 1024→1025 | 25.10 | 22.97 | -2.13 | 65,280→71,408 | unused columns (N) |

- **M** is temporal. Utilization rises with M up to the wave cap (M = 1: 0.26%; M = 128: 25.10%). M = 129 adds a one-row wave that pays a full preload and fill/drain (14.45%). Beyond the cap, utilization oscillates with period 128, and the size of the dip shrinks as more full waves amortize it (M = 2049: 23.98%). M never idles rows or columns.
- **K** is spatial in rows. For K < 128, the single K tile leaves 128 − K rows idle; they only forward sums. Past 128, a K tail (e.g. K = 129 → a 1-deep tile) idles 127 rows for a whole wave, and partial sums still drain through the full array height. Because full K tiles repeat identical full waves, K-multiples of 128 have identical utilization.
- **N** is spatial in columns. The behavior mirrors K, with columns instead of rows. A thin N tail costs slightly less than a thin K tail, because execution length depends on n_t (m + R + n_t − 2) but not on k_t.

## 4. Wave-length sensitivity (128×128, comparison set)

Buffer requirements follow the architecture contract: A-input = wave_rows·128 words and output = wave_rows·128 words.

| wave_rows | A buf words | Out buf words | Mean util % | Weighted util % | Weighted, M≥1024 % | Geomean cycles ÷ w128 | Faster/same/slower vs w128 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 32 | 4,096 | 4,096 | 5.40 | 7.61 | 7.71 | 2.545 | 0/17/90 |
| 64 | 8,192 | 8,192 | 9.45 | 13.84 | 14.32 | 1.537 | 0/23/84 |
| 128 | 16,384 | 16,384 | 15.61 | 23.44 | 25.04 | 1.000 | 0/107/0 |
| 256 | 32,768 | 32,768 | 22.31 | 35.22 | 40.03 | 0.745 | 69/38/0 |
| 512 | 65,536 | 65,536 | 26.03 | 46.94 | 57.12 | 0.676 | 69/38/0 |
| 1024 | 131,072 | 131,072 | 28.46 | 54.79 | 72.63 | 0.644 | 69/38/0 |

| (M,K,N) | w=32: util% / cycles | w=64: util% / cycles | w=128: util% / cycles | w=256: util% / cycles | w=512: util% / cycles | w=1024: util% / cycles |
|---|---:|---:|---:|---:|---:|---:|
| (1, 4096, 4096) | 0.3 / 392,192 | 0.3 / 392,192 | 0.3 / 392,192 | 0.3 / 392,192 | 0.3 / 392,192 | 0.3 / 392,192 |
| (32, 4096, 4096) | 7.7 / 423,936 | 7.7 / 423,936 | 7.7 / 423,936 | 7.7 / 423,936 | 7.7 / 423,936 | 7.7 / 423,936 |
| (128, 4096, 4096) | 7.7 / 1,695,744 | 14.3 / 913,408 | 25.1 / 522,240 | 25.1 / 522,240 | 25.1 / 522,240 | 25.1 / 522,240 |
| (512, 4096, 4096) | 7.7 / 6,782,976 | 14.3 / 3,653,632 | 25.1 / 2,088,960 | 40.1 / 1,306,624 | 57.3 / 915,456 | 57.3 / 915,456 |
| (2048, 4096, 4096) | 7.7 / 27,131,904 | 14.3 / 14,614,528 | 25.1 / 8,355,840 | 40.1 / 5,226,496 | 57.3 / 3,661,824 | 72.8 / 2,879,488 |
| (2048, 1024, 8) | 0.7 / 150,528 | 1.2 / 83,456 | 2.1 / 49,920 | 3.1 / 33,152 | 4.1 / 24,768 | 5.0 / 20,576 |
| (12544, 147, 64) | 2.6 / 274,400 | 4.8 / 149,744 | 8.2 / 87,416 | 12.8 / 56,252 | 17.6 / 40,988 | 21.6 / 33,356 |
| (129, 129, 129) | 1.9 / 6,886 | 3.0 / 4,338 | 4.3 / 3,064 | 7.3 / 1,790 | 7.3 / 1,790 | 7.3 / 1,790 |

- Longer waves help only when M exceeds the current wave length. They amortize the fixed per-wave cost (R preload cycles plus R + n_t − 2 fill/drain cycles) over more rows. For GEMMs with M ≥ 1024, capacity-weighted utilization goes from 7.7% (w=32) to 25.0% (w=128) to 72.6% (w=1024).
- GEMMs with M ≤ w are unchanged, because they already run as one wave per (K,N) tile. Small-batch or decode-like M = 1–32 shapes gain nothing from longer waves while still paying for the larger buffers.
- Returns diminish while buffer cost grows linearly. Going from 128 to 1024 multiplies both buffer requirements by 8 (16,384 → 131,072 words each), while geomean cycles fall to 0.644× of w=128 across the comparison set. Shorter waves (32, 64) cost 2.545× and 1.537× cycles.

## 5. Square array sizes under two buffer policies

- **Fixed wave**: wave_rows = 128 for every size. Only the array dimensions change, so buffer requirements scale with R and C.
- **Fixed buffer**: A-input budget = 16,384 words and output budget = 16,384 words, the 128×128/w128 requirement. wave_rows = min(A_budget // R, out_budget // C), giving 16→1024, 32→512, 64→256, 128→128, and 256→64. A word is one element; no bit width or double buffering is assumed.
- Different sizes have different PE counts, so utilization and cycles are both reported. Higher utilization on a smaller array does **not** imply fewer cycles.

| Array | PEs | Fixed-wave weighted util % | Fixed-wave Σcycles | Fixed-buffer w | Fixed-buffer weighted util % | Fixed-buffer Σcycles | Σcycles ratio (buf/wave) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 16×16 | 256 | 71.82 | 2,261,396,432 | 1024 | 90.99 | 1,784,963,657 | 0.789 |
| 32×32 | 1,024 | 55.50 | 731,621,606 | 512 | 78.29 | 518,639,241 | 0.709 |
| 64×64 | 4,096 | 38.15 | 266,117,747 | 256 | 52.27 | 194,203,571 | 0.730 |
| 128×128 | 16,384 | 23.44 | 108,258,135 | 128 | 23.44 | 108,258,135 | 1.000 |
| 256×256 | 65,536 | 13.20 | 48,053,029 | 64 | 7.39 | 85,852,249 | 1.787 |

Σcycles is summed over the comparison set, so large GEMMs dominate it. A per-shape breakdown is in `derived/comparison_all_configs.csv`.

- With a **fixed wave**, larger arrays lower utilization (16×16: 71.8% down to 256×256: 13.2% weighted) but cut total cycles, because they have more PEs. Per-wave fixed costs (R preload, R + n_t fill/drain) grow with array size while the wave length stays at 128.
- With a **fixed buffer**, small arrays get longer waves and amortize better (16×16: 91.0%). The 256×256 array gets w = 64 and loses more (7.4%). So the policy changes how the sizes rank on utilization, and a size comparison is only meaningful with its buffer policy stated.

## 6. Equal-PE rectangular arrays (16,384 PEs): 64×256, 128×128, 256×64

Notation is rows×cols. Rows hold K and columns hold N. With equal PE counts, the ordering by cycles and the ordering by utilization are identical, so the faster array is the better-utilized one.

**fixed wave** (64x256_w128, 128x128_w128, 256x64_w128)

| Config | A buf words | Out buf words | Weighted util % | Σcycles | Sole wins |
|---|---:|---:|---:|---:|---:|
| 64x256_w128 | 8,192 | 32,768 | 23.42 | 108,347,276 | 21 |
| 128x128_w128 | 16,384 | 16,384 | 23.44 | 108,258,135 | 11 |
| 256x64_w128 | 32,768 | 8,192 | 16.94 | 149,835,157 | 10 |
Ties (identical cycles): 65.

| Comparison category | 64x256_w128 | 128x128_w128 | 256x64_w128 | tie |
|---|---:|---:|---:|---:|
| cmp_dnn_illustrative | 3 | 2 | 2 | 10 |
| cmp_irregular | 5 | 2 | 0 | 0 |
| cmp_k_axis | 8 | 0 | 0 | 7 |
| cmp_llm_projection | 0 | 0 | 0 | 21 |
| cmp_m_axis | 0 | 0 | 0 | 19 |
| cmp_n_axis | 2 | 4 | 6 | 3 |
| cmp_skinny | 0 | 2 | 2 | 0 |
| cmp_square | 3 | 1 | 0 | 4 |
| cmp_wide | 0 | 0 | 0 | 4 |

**fixed buffer** (64x256_w64, 128x128_w128, 256x64_w64)

| Config | A buf words | Out buf words | Weighted util % | Σcycles | Sole wins |
|---|---:|---:|---:|---:|---:|
| 64x256_w64 | 4,096 | 16,384 | 13.83 | 183,477,488 | 13 |
| 128x128_w128 | 16,384 | 16,384 | 23.44 | 108,258,135 | 75 |
| 256x64_w64 | 16,384 | 4,096 | 9.66 | 262,689,547 | 0 |
Ties (identical cycles): 19.

| Comparison category | 64x256_w64 | 128x128_w128 | 256x64_w64 | tie |
|---|---:|---:|---:|---:|
| cmp_dnn_illustrative | 2 | 13 | 0 | 2 |
| cmp_irregular | 2 | 5 | 0 | 0 |
| cmp_k_axis | 6 | 9 | 0 | 0 |
| cmp_llm_projection | 0 | 12 | 0 | 9 |
| cmp_m_axis | 0 | 14 | 0 | 5 |
| cmp_n_axis | 0 | 15 | 0 | 0 |
| cmp_skinny | 0 | 4 | 0 | 0 |
| cmp_square | 3 | 5 | 0 | 0 |
| cmp_wide | 0 | 1 | 0 | 3 |

Per-shape winners are in `derived/equal_pe_winners.csv`. Tie breakdown (which arrays share the minimum): fixed_wave: 64x256|128x128 ×65; fixed_buffer: 64x256|128x128 ×19.

Measured patterns (fixed-wave policy unless noted):

- **The mechanism is the per-wave fixed cost.** The model's measured wave length grows with R twice (R preload clocks, then drain through all R rows) but with n_t only once. Rows are therefore the expensive dimension. 64×256 and 128×128 have the same 2R + C (384), so they **tie on every GEMM whose K and N are multiples of 256**. That covers all M-axis sweep points and all LLaMA-like projections. 256×64 has 2R + C = 576 and is slower on those shapes. Example: (2048, 256, 256): 32,640 / 32,640 / 44,928 cycles (64×256 / 128×128 / 256×64).
- **64×256 (few rows, many columns) wins when K is small or has a tail.** Examples: (256, 64, 256): 1,020 / 2,040 / 5,616 cycles (64×256 / 128×128 / 256×64); (3136, 64, 256): 12,686 / 25,372 / 69,944 cycles (64×256 / 128×128 / 256×64); (129, 129, 129): 1,917 / 3,064 / 3,705 cycles (64×256 / 128×128 / 256×64). It also wins tiny GEMMs such as (16,16,16), because preload and drain are only 64 deep.
- **256×64 (many rows, few columns) wins only when N ≤ 64 and K > 128.** There it needs a single N tile, and its 256-deep tiles save K tiles compared with 128 rows. Examples: (2048, 1024, 8): 67,072 / 49,920 / 41,344 cycles (64×256 / 128×128 / 256×64); (12544, 147, 64): 93,492 / 87,416 / 68,796 cycles (64×256 / 128×128 / 256×64); (256, 256, 32): 2,288 / 1,656 / 1,340 cycles (64×256 / 128×128 / 256×64). With K = 128 and small N it loses, because half its rows idle: (1024, 128, 16): 4,320 / 3,184 / 5,232 cycles (64×256 / 128×128 / 256×64).
- **128×128 wins when N is between 65 and 128,** or when K and N are moderate and not aligned to 256. Examples: (256, 256, 128): 3,056 / 2,040 / 2,808 cycles (64×256 / 128×128 / 256×64); (784, 1152, 128): 46,116 / 31,122 / 48,020 cycles (64×256 / 128×128 / 256×64); (2048, 1024, 128): 97,792 / 65,280 / 89,856 cycles (64×256 / 128×128 / 256×64).
- **Fixed-buffer policy:** both rectangles drop to w = 64, because their long side sets one buffer requirement. Twice as many waves then pay the fixed cost. 128×128 takes 75 sole wins, 64×256 takes 13, and 256×64 takes 0. 64×256's remaining wins are all small-K shapes (K ≤ 77) plus the all-tail (129,129,129): (256, 64, 256): 1,784 / 2,040 / 10,208 cycles (64×256 / 128×128 / 256×64).
- No equal-PE shape wins everywhere, and the ranking depends on the buffer policy. These are single-GEMM, serial, monolithic-array results. They are not evidence for or against splitting one array into concurrent subarrays.

## 7. Candidate inputs for a future scheduler (not implemented; no thresholds claimed)

These are measurable quantities that separated good cases from bad ones. They are candidate features for evaluation, not decision rules.

- **Spatial occupancy per wave:** k_t/R and n_t/C, including the tails `k_tail` and `n_tail`. Spatial waste depends on these and not on M.
- **Stream length per wave vs. fixed per-wave cost:** m_t compared with R (preload) and R + n_t − 2 (fill/drain). Small m_t, including an M tail just past a multiple of wave_rows, is the temporal-waste pattern.
- **Tail classes:** a 1-wide or narrow N tail, a 1-deep or shallow K tail, and a short M tail have different mechanisms (columns, rows, amortization) and different costs.
- **K/N aspect ratio:** this decides which equal-PE rectangle fits best.
- **Buffer budget:** this sets the feasible wave length, and so how much M can amortize per wave.
- **Number of waves and the fraction that are tails:** this shows whether a mode change would affect most of the runtime or only a tail.

None of these establish that reconfiguring would help. Reconfiguration cost, subarray concurrency, and memory service are not modeled (see §8).

## 8. Simulator assumptions that limit these conclusions

- **Ideal memory service:** A, B, and outputs are always available at the array edge. There is no DRAM latency or bandwidth limit and no SRAM bank conflicts. Buffer sizes are requirements, not simulated. Boundary word counts are not DRAM traffic.
- **Serial waves:** there is no double-buffered weight preload and no overlap of one wave's drain with the next wave's preload or fill. This is a large part of the baseline's ceiling. An overlapped design would be faster and would rank configurations differently, especially for large arrays and small M.
- **Weights are reloaded every wave.** Weights are not retained across M waves of the same (K,N) tile.
- **No reconfiguration cost** is modeled, because no reconfigurable hardware exists in the model. Each configuration here is a separate fixed array.
- **No subarray concurrency:** each array runs one wave at a time. Equal-PE comparisons are between monolithic arrays, not partitioned ones running independent GEMMs side by side.
- **Outputs always drain through the full array height.** A short K tile does not exit early.
- Dense shape-only execution: no sparsity, no precision-dependent timing, no clock frequency. All latencies are in cycles.
- Illustrative DNN/LLM shapes are not traces. Category means depend on which shapes were chosen.

## 9. Files

- `csv/gemm_<config>.csv`: one row per (GEMM, config), with direct counters and derived metrics.
- `derived/comparison_all_configs.csv`: the comparison set across all configs, in long form. `derived/equal_pe_winners.csv` holds the equal-PE winners.
- `waves/<config>.jsonl`: raw per-wave simulator summaries and per-PE MAC counts (base64(zlib(uint32 little-endian, row-major R·C))). `waves/<config>.identity.json` binds each cache to the simulator hash and config.
- `traces/`: cycle-by-cycle JSONL traces and per-PE count maps (`.npy`) for representative cases. `traces_index.json` lists them.
- `validation/`: the precheck and the full validation report. `manifest.json` holds hashes and configuration. `plots/`: figures.

