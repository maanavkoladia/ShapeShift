# CLAUDE.md — ShapeShift

Guidance for Claude Code (and other agents) working in this repository.

## What this is

A cycle-by-cycle, register-level Python model of a **fixed** stationary-RHS
(weight-stationary) systolic array, plus data-collection studies built on it.
`systolic/model.py` is the **source of truth**. Read `docs/architecture.md`
before interpreting any number: K maps to physical rows, N to columns, M streams
through time in waves of at most `wave_rows`.

## Hard rules

- **Never modify `systolic/model.py`.** Its SHA-256
  (`3ab1900c038dd794d325341bce476b7b676b7694c10b50298744791d6023e373`) is bound
  into every manifest and wave cache. Changing it invalidates all results.
- **Do not edit or regenerate `results/`** (the prior 64×64 study) or the
  scripts whose hashes it records (`experiments/*.py`), unless fixing a
  demonstrated error.
- Keep fixed-array experiments independent of the Phase 2 fabric and mapper.
  Phase 2 measures core waves through the same simulator and composes parallel
  rounds in a separate module. Memoization is allowed only for identical,
  independent, shape-only waves with direct validation.
- "Array-boundary" input words (`weights_in`, `activations_in`) are **not**
  DRAM traffic. Never describe them that way.
- Label DNN/LLM shapes as *illustrative* unless taken from a real trace.
- Utilization is a fraction: useful MACs / (R·C·total cycles), with preload
  included and **all** physical PEs in the denominator.

## Environment

- System Python is 3.14 with no pip. A local venv at `.venv/` (gitignored)
  has numpy + matplotlib, installed from `experiments/requirements.txt`.
  The simulator and sweeps need only the standard library; plots need the venv.
- The machine has 4 cores and about 3 GB RAM. One 128×128 wave with M=K=N=128
  takes ≈1.8 s, and one 256×256 wave takes ≈11.5 s. Long sweeps run in the
  background and can be resumed.

## Commands

```bash
python3 verify_model.py                                # focused model audit
python3 simulate.py --m 128 --k 64 --n 64             # single GEMM, default 64x64
.venv/bin/python experiments/run_gemm_sweep.py        # prior 64x64 study (don't rerun)
```

## 128×128 study (`experiments/study128/` → `results_study128/`)

Run every step from the repo root with `.venv/bin/python`, in this order:

```bash
.venv/bin/python experiments/study128/run_study.py      # precheck + measure waves + CSVs + manifest (resumable)
.venv/bin/python experiments/study128/run_study.py --compose-only   # rebuild CSVs from cached waves
.venv/bin/python experiments/study128/traces.py         # direct traces + per-PE maps (run AFTER sweep)
.venv/bin/python experiments/study128/validate.py       # full validation -> validation/validation_report.json
.venv/bin/python experiments/study128/analyze.py        # analysis.md, summary.json, derived/*.csv
.venv/bin/python experiments/study128/plots.py          # plots/*.png
```

- `configs.py`: 18 distinct configs. Baseline is 128×128 with w=128. The others are a wave sweep
  (w=32…1024), squares 16…256, and equal-PE rectangles 64×256 and 256×64. Square and rectangle
  configs each come in two policies: fixed wave (w=128) or a fixed buffer of 16,384 A words plus
  16,384 output words, where w = min(A//R, out//C).
- `workloads.py`: the baseline set is the M,N grid 1..256 at K=128 plus all categories
  (≈66.6k unique shapes). The comparison set (~107 shapes) runs on every config.
- `waves.py`: exact wave memoization. `wave_frequencies` counts tiles exactly, and validation checks
  it against the model's own loop enumeration. `compose` sums the measured counters plus a
  5-way capacity breakdown computed from raw per-PE counts.
- Wave caches live in `waves/<config>.jsonl`, with PE counts stored as base64(zlib(uint32 LE)).
  An identity file binds each cache to the simulator hash. The loader truncates a partial trailing
  line, so **never run two processes that load the same cache concurrently**: `traces.py` and
  `validate.py` must wait until `run_study.py` has finished.
- The full sweep took 101.6 min on 4 cores (17,886 waves). To wait on it, don't use
  `while pgrep -f run_study.py`: that pattern matches the waiting shell's own command line, so it
  never exits. Use `pgrep -f "[r]un_study.py"`, or wait on the PID.
- Changing a workload shape only needs `--compose-only` if its waves are already cached.
  Otherwise rerun `run_study.py`, which measures only the missing waves.
- The baseline config (128x128_w128) also belongs to the wave, square, and rect studies, and its
  CSV has about 66.6k rows. Any cross-config aggregate must first call `analyze.comparison_only(data)`.
  Otherwise the baseline's extra rows silently skew the comparison.
- After editing any `experiments/study128/*.py`, rerun `--compose-only` so that
  `manifest.json` records the final source hashes. Then rerun validate → analyze → plots.
- README numbers come from `summary.json` and `validation_report.json`. Check any number derived
  by hand before writing it down.
- Equal-PE text in `analyze.py` must stay backed by the measured numbers. Don't assert winners
  without checking `derived/equal_pe_winners.csv`.
