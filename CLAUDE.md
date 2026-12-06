# CLAUDE.md — ShapeShift

Guidance for Claude Code (and other agents) working in this repository.

## What this is

ShapeShift (ECE 382N, Group 17) asks whether one fixed pool of systolic-array PEs
can run as one array or as 2/4 smaller cores, chosen per GEMM, to cut total cycles.

- **Phase 1:** a cycle-by-cycle, register-level Python model of a **fixed**
  stationary-RHS (weight-stationary) array, plus the 64×64 and 128×128
  characterization studies. `systolic/model.py` is the **source of truth**. Read
  `docs/architecture.md` before interpreting any number: K maps to physical rows,
  N to columns, and M streams through time in waves of at most `wave_rows`.
- **Phase 2 software** (repo root plus `systolic/`):
  - partitionable fabric (`fabric.py`) and memory model (`memory.py`)
  - DP and fast schedulers (`scheduler.py`, `fast_scheduler.py`)
  - learned and heuristic costs (`learned_cost.py`, `mapper.py`)
  - planning gate (`budget_planner.py`) and RTL cycle estimator (`rtl_cost.py`)

  Each study has a `benchmark_*.py` and a `verify_*.py` script, and writes to a
  `results_*/` directory. The narrative for each study is in `docs/*.md`.
- **RTL** (`rtl/`): a 64-PE SystemVerilog fabric (four 4×4 blocks), plus a fixed
  8×8 baseline built from the same source. Both are checked every clock against
  `systolic/model.py` in Verilator. `rtl/study/` holds the multicast, port-sweep and
  replay study. Interface: `rtl/README.md`. Results: `rtl/RESULTS.md`.
- **Report** (`report/`, LaTeX) and **talk** (`presentation/`, Beamer plus `script.md`).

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

## Phase 2 software and RTL commands

```bash
python -B analyze_next_steps.py --verify   # 41 unit tests + model audit (~2 s); see results_next_steps/verification.txt
python -B benchmark_<study>.py             # fabric, scheduler, cnn, learned, generalization, memory, replay,
                                           # partitions, small_models, performance, next_steps
python3 rtl/run_regression.py              # needs Verilator 5 (--timing) + C++20; rtl/scripts/fetch_tools.sh on Ubuntu
python3 rtl/study/run_study.py             # RTL port sweep + replay (~1 min); writes rtl/study/results/
```

- Verilator is not installed on this machine, so RTL numbers come from
  `rtl/RESULTS.md` and `rtl/study/results/*.csv`. Do not claim a fresh RTL rerun.
- No synthesis or routed timing exists: the Vivado scripts were never run. Every
  speedup is in cycles at a common clock.
- Host planning times in `results_next_steps/` were measured on a Windows Intel host
  (CPython 3.11.7). They are not reproducible here; cycle counts are deterministic.

## Report and presentation

```bash
cd report && latexmk -pdf main.tex && cp main.pdf ShapeShift_Final_Report.pdf   # must build with 0 warnings/overfull boxes
cd presentation && make            # regenerates figures/*.png from results files, then slides.pdf
python3 presentation/count_words.py # per-speaker word count / timing for script.md
```

- The report follows the 7 required headings of `ProjectReport-379K.pdf`, with a
  10-page body limit excluding appendices. The current version is 14 pages: a
  9-page body (references included) plus appendices. Section 2.2 covers the
  Phase 1 fixed-array kernel profiling. The pre-revision
  19-page version is in `report/old/` (self-contained; build it inside that folder).
- **Every number in the report, slides and script must trace to a file in
  `results*/`, `rtl/study/results/`, or `rtl/RESULTS.md`.** Don't round values
  beyond what the source shows: write "21.2–29.5%", not "21–30%".
- **The report prints no file paths, "Source:" lines, or repo/GitHub links**, and
  cites only outside literature (no team proposal/update decks). Keep traceability
  in the generator scripts instead. Don't mention synthesis, routing, Vivado, or a
  clock/area penalty in the report.
- Report data figures (`kernels.png`, `replay.png`, `memory.png`) come only from
  `.venv/bin/python report/figures/make_figures.py`, which reads the CSVs.
- Slide plots are generated only by `presentation/figures/make_plots.py`, which reads
  the CSVs directly. Never type plot values in by hand.
- Headline numbers that appear in the report, slides and script all at once:
  - RTL fixture: 63 / 81 / 49 cycles (fixed / 4-way unicast / 4-way multicast)
  - RTL replay oracle: 1.069× unicast / 1.116× multicast, 12/12 wins
  - 128×128 matched-memory savings: 11.8–29.5%
  - decoder decode step: 5.04 → 3.09 ms
  - correctness: 41 tests, 10/10 injected RTL faults caught

  If any of these change, update all three documents.
- Spell the team as Ibraheem Moin, **Maanav** Koladia, Mazen Hassouna. The proposal
  spells it "Maanov", which is a typo. EIDs and the final ownership table still
  need team confirmation (TODOs in `report/main.tex` and `report/sections/team.tex`).
