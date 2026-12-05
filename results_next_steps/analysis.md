# Follow-up results

All extension results are analytical 64-PE estimates. Planning uses the separate 128x128 frozen-predictor contract.
RTL validation reuses immutable snapshots of checked simulations; no new RTL runs or routed timing are claimed.

Estimator matched 1632 / 1632 saved RTL measurements and 24 / 24 composed scheduling oracles.
Fixed baselines may tune both tested output mappings. Every hardware arm has equal PE and buffer budgets.

| Extension | Speedup vs original adaptive | Adaptive / matched fixed speedup | Improved / regressed cases |
|---|---:|---:|---:|
| stream | 1.000x | 1.099x | 0 / 0 |
| accumulate | 0.974x | 1.136x | 21 / 49 |
| prefetch | 1.079x | 1.194x | 53 / 17 |
| both | 1.028x | 1.227x | 35 / 34 |
| accumulate_forward | 1.074x | 1.125x | 33 / 0 |
| both_forward | 1.138x | 1.220x | 57 / 13 |

Geometric means give equal weight to each of 70 workload/port/multicast cases.

| Workload | Policy | Cold setup ms | Total ms, one use | Speedup vs fixed |
|---|---|---:|---:|---:|
| vgg16 | fixed | 0.0000 | 10.5848 | 1.000x |
| vgg16 | heuristic | 0.6171 | 9.3271 | 1.135x |
| vgg16 | neural | 7.1528 | 15.8628 | 0.667x |
| vgg16 | exact_cold | 42178.1354 | 42186.8451 | 0.000x |
| vgg16 | exact_precompiled | 0.0000 | 8.7152 | 1.215x |
| vgg16 | budgeted | 0.6442 | 9.3542 | 1.132x |
| prefill | fixed | 0.0000 | 15.4429 | 1.000x |
| prefill | heuristic | 1.3452 | 16.5921 | 0.931x |
| prefill | neural | 5.9893 | 21.2420 | 0.727x |
| prefill | exact_cold | 16846.8020 | 16862.0487 | 0.001x |
| prefill | exact_precompiled | 0.0000 | 15.2519 | 1.013x |
| prefill | budgeted | 1.3860 | 16.6329 | 0.928x |
| decode | fixed | 0.0000 | 5.0395 | 1.000x |
| decode | heuristic | 1.3814 | 4.4648 | 1.129x |
| decode | neural | 5.9247 | 9.0089 | 0.559x |
| decode | exact_cold | 8158.8319 | 8161.9153 | 0.001x |
| decode | exact_precompiled | 0.0000 | 3.0900 | 1.631x |
| decode | budgeted | 1.4128 | 4.4962 | 1.121x |

The table charges measured CPU planning plus simulated cycles at an assumed 1 GHz. Exact-precompiled excludes its separately recorded offline profiling cost.
Full profiling is measured once from an empty wave cache for each workload; scenario totals replay that measured setup cost.
Cache hits reuse an immutable prepared shape signature. Rebuilding a signature or changing dimensions requires new setup.
The budget gate uses a fixed 60-second profiling allowance and a 5% heuristic uncertainty allowance; neither guarantees a profitable decision.

41 unit tests and 7 register-model audit cases passed
