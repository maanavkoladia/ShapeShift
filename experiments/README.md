# Fixed-array experiment harness

The simulator is unmodified. Config is fixed to rows=64, cols=64, wave_rows=128.
There is no reconfigurable architecture or scheduler implementation.

From the project directory, using Python 3.10+:

```powershell
python -m pip install -r experiments/requirements.txt
python experiments/run_gemm_sweep.py
```

The second command generates CSV, analysis, and all figures. The default is up
to eight worker processes; `--workers 4` reduces CPU use. Plotting uses the Agg
backend and never opens windows. The experiment itself uses only the standard
library. `--skip-plots` runs without third-party dependencies.

## Exact measured-wave reuse

Running 50,071 entire GEMMs independently would repeat a great deal of identical
cycle-stepped work. The existing simulator clears its state for every serial
N/M/K wave; shape-only behavior depends only on the wave's (m,k,n) dimensions.
The harness therefore calls the ORIGINAL `Simulator(Config(...)).run(Gemm(...))`
for each distinct wave, and stores the resulting metrics and per-PE MAC counts.
Whole-GEMM results sum the measured counters; final-output counts use only final
K tiles. This is memoization of actual cycle simulation, not a timing formula,
new simulator, or analytical approximation. The original utilization definition
is applied to the summed original MAC and cycle counters.

Before each run, seven uncached full GEMMs validate equivalence of all counters,
both utilization definitions, and all 4096 PE counts. The numeric audit remains
available separately as `python -m scripts.checks.verify_model`. `--direct` bypasses memoization
and runs all full GEMMs through the original model (much slower).

The adapter is valid only for this model's independent, serial, shape-only waves.
It is NOT valid for overlapped waves, stateful memory stalls, retained weights,
or data-dependent sparsity. Cache identity is bound to the exact model SHA-256
and configuration. Changing the simulator requires a new cache/output directory.

## Outputs and reproducibility

- `results/baseline64/gemm_utilization_64x64.csv`: 50,071 unique (M,K,N) records. Category
  membership is a semicolon-separated set, allowing overlap without duplicate rows.
- `results/baseline64/measured_waves.jsonl`: raw per-wave original simulator summaries and
  all 4096 PE counts, compressed as base64(zlib(little-endian uint64 array)).
  `measured_waves.pe_counts(record)` decodes a record. Summing the recorded PE
  counts over a GEMM's waves reconstructs the GEMM's per-PE activity totals.
- `results/baseline64/composition_validation.json`: direct-versus-cached equality checks.
- `results/baseline64/dataset_validation.json`: coverage, raw PE-counter integrity, and two
  additional full-size DNN checks from `python experiments/verify_results.py`.
- `results/baseline64/manifest.json`: source/configuration hashes, CSV hash, runtime context.
- `results/baseline64/analysis.md`, `summary.json`, and six PNG figures.

Re-running resumes from the measured-wave cache. If manually interrupting during
a cache write, remove any incomplete final JSONL line before resuming. Existing
CSV/analysis/plots are regenerated. `--output-dir PATH` uses a separate output set.

The CSV's `cycles` is end-to-end modeled time including preload; `execution_cycles`
excludes preload but includes fill/drain. `mac_utilization` and
`execution_mac_utilization` are fractions, not percentages. `available_pe_cycles`
is 4096*cycles; `idle_pe_cycles` is that capacity minus useful MACs. Mean active
and idle PEs are temporal averages derived from those measured counters, not
instantaneous samples. `weights_in` and `activations_in` are array-boundary words,
not DRAM traffic. No frequency or wall-clock hardware latency is assumed.

## Workload methodology

Controlled squares include the requested dimensions plus 191/193. Skinny/wide
cases are matched transposes with both large dimensions 512/1024. Irregular
cases use the full 18-by-18 M/N product at K=64/256/768. All 19 DNN examples are
included. Boundary coverage is every M,N=1..128 at K=64/256/768. Additional
one-axis M/N and K sweeps isolate actual hardware and wave-buffer boundaries.

Category means are unweighted; the report also gives a capacity-cycle-weighted
overall utilization. The dense boundary grid dominates the overall unweighted
mean and is not a production-workload distribution. Figures do not interpolate
missing boundary cases. Line plots explicitly join measured discrete points.

## Regenerate only the report or plots

```powershell
python experiments/analyze_results.py
python experiments/plot_results.py
```
