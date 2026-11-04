# Fixed 64 x 64 GEMM characterization

## Method and provenance

The unchanged `systolic/model.py` is the source of truth. C[M,N] = A[M,K] B[K,N]. K maps to physical rows, N to columns, and M streams through time in waves of at most 128. Preloading and execution are serial; all physical rows remain in the output path. The main utilization is useful MACs / (4096 * total cycles), including preload.

Every distinct independent wave was run cycle by cycle through the original simulator. Identical shape-only waves reuse recorded simulator results. GEMM counters sum those measurements using the original N/M/K tiling order; final-output counts use only the final K tile. No analytical cycle approximation was substituted. Full uncached GEMMs were checked against composed counters, both utilization definitions, and all 4096 PE counts; see composition_validation.json. `--direct` disables memoization. Numerical correctness was separately checked by verify_model.py.

The manifest records the simulator/experiment hashes. measured_waves.jsonl preserves raw simulator summaries and compressed per-PE counters (base64, zlib, 4096 little-endian uint64 values). All CSV latency fields are cycle counts; no clock rate, DRAM latency, or physical timing is inferred.

## Coverage and overall statistics

- Unique GEMMs: **50,071**; duplicate cases: **0**.
- Dense boundary grid: **49,152** rows; all M,N=1..128 at K=64,256,768.
- Unweighted mean utilization (each unique GEMM once): **16.0785%**.
- Capacity-cycle-weighted utilization (sum MACs / sum capacity): **19.8009%**.
- Mean over the 1,233 unique category-study GEMMs: **17.4899%**.
- Minimum: **0.008181%**; maximum: **40.251572%**.
- Overall means describe this experiment design, not the distribution of production workloads. The dense boundary grid dominates the unweighted overall mean.

## Five lowest-utilization GEMMs

| M | K | N | Utilization % | Total cycles | Execution cycles | MACs |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 64 | 0.008181 | 191 | 127 | 64 |
| 1 | 64 | 1 | 0.012207 | 128 | 64 | 64 |
| 1 | 128 | 1 | 0.012207 | 256 | 128 | 128 |
| 1 | 256 | 1 | 0.012207 | 512 | 256 | 256 |
| 1 | 512 | 1 | 0.012207 | 1024 | 512 | 512 |

## Five highest-utilization GEMMs

| M | K | N | Utilization % | Total cycles | Execution cycles | MACs |
|---:|---:|---:|---:|---:|---:|---:|
| 128 | 64 | 64 | 40.251572 | 318 | 254 | 524288 |
| 128 | 64 | 128 | 40.251572 | 636 | 508 | 1048576 |
| 128 | 64 | 192 | 40.251572 | 954 | 762 | 1572864 |
| 128 | 64 | 256 | 40.251572 | 1272 | 1016 | 2097152 |
| 128 | 128 | 64 | 40.251572 | 636 | 508 | 1048576 |

Ties are sorted by M, K, N; the five listed best cases are not necessarily unique optima.

## Shape categories

| Category | Cases | Mean % | Min % | Max % |
|---|---:|---:|---:|---:|
| square | 174 | 22.3868 | 0.0122 | 40.2516 |
| skinny | 50 | 22.4752 | 6.1069 | 40.2516 |
| wide | 50 | 14.3173 | 4.0404 | 25.1969 |
| irregular | 972 | 16.4037 | 0.5469 | 40.0321 |
| realistic | 19 | 34.6894 | 20.5021 | 40.2516 |

Categories are nonexclusive metadata on deduplicated rows. Category means are unweighted and depend on the chosen shapes. Skinny/wide cases are matched transposes; other category averages alone do not establish a causal shape advantage.

## N boundaries with M=128, K=64

| M | K | N | Utilization % | Total cycles | Execution cycles | MACs |
|---:|---:|---:|---:|---:|---:|---:|
| 128 | 64 | 63 | 39.747634 | 317 | 253 | 516096 |
| 128 | 64 | 64 | 40.251572 | 318 | 254 | 524288 |
| 128 | 64 | 65 | 22.687609 | 573 | 445 | 532480 |
| 128 | 64 | 127 | 40.000000 | 635 | 507 | 1040384 |
| 128 | 64 | 128 | 40.251572 | 636 | 508 | 1048576 |
| 128 | 64 | 129 | 28.956229 | 891 | 699 | 1056768 |
| 128 | 64 | 191 | 40.083945 | 953 | 761 | 1564672 |
| 128 | 64 | 192 | 40.251572 | 954 | 762 | 1572864 |
| 128 | 64 | 193 | 31.927213 | 1209 | 953 | 1581056 |
| 128 | 64 | 255 | 40.125885 | 1271 | 1015 | 2088960 |
| 128 | 64 | 256 | 40.251572 | 1272 | 1016 | 2097152 |
| 128 | 64 | 257 | 33.660773 | 1527 | 1207 | 2105344 |

## M boundaries with K=N=64

| M | K | N | Utilization % | Total cycles | Execution cycles | MACs |
|---:|---:|---:|---:|---:|---:|---:|
| 63 | 64 | 64 | 24.901186 | 253 | 189 | 258048 |
| 64 | 64 | 64 | 25.196850 | 254 | 190 | 262144 |
| 65 | 64 | 64 | 25.490196 | 255 | 191 | 266240 |
| 127 | 64 | 64 | 40.063091 | 317 | 253 | 520192 |
| 128 | 64 | 64 | 40.251572 | 318 | 254 | 524288 |
| 129 | 64 | 64 | 25.343811 | 509 | 381 | 528384 |
| 191 | 64 | 64 | 33.450088 | 571 | 443 | 782336 |
| 192 | 64 | 64 | 33.566434 | 572 | 444 | 786432 |
| 193 | 64 | 64 | 33.682373 | 573 | 445 | 790528 |
| 255 | 64 | 64 | 40.157480 | 635 | 507 | 1044480 |
| 256 | 64 | 64 | 40.251572 | 636 | 508 | 1048576 |
| 257 | 64 | 64 | 31.076179 | 827 | 635 | 1052672 |

## K boundaries with M=128, N=64

| M | K | N | Utilization % | Total cycles | Execution cycles | MACs |
|---:|---:|---:|---:|---:|---:|---:|
| 128 | 31 | 64 | 19.496855 | 318 | 254 | 253952 |
| 128 | 32 | 64 | 20.125786 | 318 | 254 | 262144 |
| 128 | 33 | 64 | 20.754717 | 318 | 254 | 270336 |
| 128 | 63 | 64 | 39.622642 | 318 | 254 | 516096 |
| 128 | 64 | 64 | 40.251572 | 318 | 254 | 524288 |
| 128 | 65 | 64 | 20.440252 | 636 | 508 | 532480 |
| 128 | 127 | 64 | 39.937107 | 636 | 508 | 1040384 |
| 128 | 128 | 64 | 40.251572 | 636 | 508 | 1048576 |
| 128 | 129 | 64 | 27.044025 | 954 | 762 | 1056768 |
| 128 | 191 | 64 | 40.041929 | 954 | 762 | 1564672 |
| 128 | 192 | 64 | 40.251572 | 954 | 762 | 1572864 |
| 128 | 193 | 64 | 30.345912 | 1272 | 1016 | 1581056 |
| 128 | 255 | 64 | 40.094340 | 1272 | 1016 | 2088960 |
| 128 | 256 | 64 | 40.251572 | 1272 | 1016 | 2097152 |
| 128 | 257 | 64 | 32.327044 | 1590 | 1270 | 2105344 |

## Findings and interpretation

1. **N=64 is a real spatial boundary.** At M=128,K=64, N=64 to 65 changes utilization from 40.252% to 22.688% (-17.564 percentage points). The extra column creates another serial wave whose one-column tail still pays loading and drain costs. The N-boundary table shows this recurring at larger multiples, with a diminishing relative tail penalty.

2. **M=64 is not a tiling boundary here.** With K=N=64, M=63/64/65 gives 24.901% / 25.197% / 25.490%. The first M-wave boundary is 128 to 129: 40.252% to 25.344%. M controls stream length and overhead amortization; it is not the number of occupied PE rows.

3. **K needs explicit scheduling attention.** For M=128,N=64, K=64 to 65 changes utilization from 40.252% to 20.440%. K tails leave physical rows without useful MACs while sums still traverse the full array height.

4. **Small/skinny/wide mean different things under stationary RHS.** The M,N<=16 boundary subset averages 0.764%. Skinny cases average 22.475%; wide cases average 14.317%. Skinny utilization exceeds its matched wide transpose in 50/50 pairs. A large M cannot compensate for very small N; small M also repeats poorly amortized fill/drain across wide N tiles. Square shape alone is not a reliable rule.

5. **Increasing full K tiles does not improve utilization in this model.** The largest absolute utilization difference between the K=64 and K=768 boundary surfaces is 0 (fractional units). Full K tiles repeat identical serial work, scaling MACs and cycles together. All three heatmap panels may therefore look identical; this is a measured outcome, not duplicated data.

6. **Even the best measured case reaches only 40.252% overall.** The model reloads weights each wave, caps M at 128 per wave, and does not overlap loading or drain. A high-utilization dense block still has overhead. This is a scheduling/buffering assumption of the baseline, not a universal ceiling for commercial 64x64 arrays.

## Cycles versus utilization

Pearson correlation across these cases: utilization versus total cycles = 0.1338; versus log10(total cycles) = 0.2495. These are descriptive statistics, not a causal latency comparison: larger GEMMs do more work. At fixed MAC count, higher utilization necessarily implies fewer cycles by the metric definition. The cycles/MAC panel is the exact identity 1/(4096*utilization), so it is not independent evidence. The scatter includes execution-cycle and end-to-end-cycle views.

## Candidate rules to evaluate later (not a scheduler)

- Use **active K depth and N width**, not M and N alone, to identify spatially underfilled waves. K<=32 and/or N<=32, including remainder tiles, are candidates for smaller subarrays.
- Treat **small M waves** as an overhead-amortization problem. Consider packing independent work or overlapping waves, subject to real buffer and bandwidth constraints.
- Separate full interior tiles from tails. Small K/N remainders after multiples of 64 merit special handling; an M remainder after a multiple of 128 is a distinct temporal-tail case.
- Aligned K/N tiles with sufficiently long M streams are candidates to retain the large-array mode. The data does not prove that switching modes would improve their latency.
- Measure equal-total-PE split modes, memory traffic, and scheduling overhead before setting thresholds. A single 32x32 array has one quarter of the PEs: higher utilization alone does not prove faster execution. Neither split-mode speedups nor a 32x32 preference were measured here.

## Limitations

Dense integer shape-only execution; no sparsity skips, finite memory bandwidth, bank conflicts, reconfiguration costs, numerical format timing, or inter-wave overlap. DNN cases are labeled representative shapes, not exact network implementations. These findings characterize only the existing fixed model and its documented buffer/schedule assumptions.

## Additional dataset verification

Coverage, invariants, and raw per-PE counter integrity passed for 50,071 CSV rows and 8,280 stored wave records. The stored records include extra validation-only wave shapes.

- Direct uncached GEMM (12544, 147, 64): 93,492 cycles; all counters and all 4096 PE counts match the cached result.
- Direct uncached GEMM (197, 768, 768): 83,088 cycles; all counters and all 4096 PE counts match the cached result.
