# ShapeShift Python tools

Run commands from the repository root with Python 3.10 or later.

| Folder | Purpose | Example |
| --- | --- | --- |
| [cli/](cli/) | Inspect a GEMM or compile a workload schedule | `python -m scripts.cli.simulate --m 128 --k 64 --n 64` |
| [benchmarks/](benchmarks/) | Run fabric, scheduler, memory, or workload studies | `python -m scripts.benchmarks.benchmark_scheduler --help` |
| [analysis/](analysis/) | Summarize measurements and audit artifacts | `python -m scripts.analysis.analyze_next_steps --help` |
| [checks/](checks/) | Model audit and software regression tests | `python -m scripts.checks.verify_model` |

Run the software test suite:

```bash
python -m unittest discover -s scripts/checks -p "verify_*.py"
```

The older fixed-array characterization harnesses remain in [experiments/](../experiments/). The RTL runner is `python rtl/run_regression.py` and requires Verilator. Command examples for individual studies are in [docs/](../docs/).

Historical result files retain their original identifiers and hashes. The follow-up audit verifies the original benchmark sources against Git revision `a97f200` when it reads a manifest with pre-move paths. Use a checkout with that revision in its history. Newly generated manifests record the new source paths. The audit writes its summary and optional verification log to the selected `--output` directory.
