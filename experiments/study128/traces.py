"""Cycle-by-cycle traces and per-PE activity maps for representative baseline cases.

Each case is a DIRECT, uncached full-GEMM run of the unmodified simulator on the
128x128 / wave_rows=128 baseline. Its per-cycle records are streamed into a
compact JSONL file. Active-PE coordinates are reduced to per-cycle active row
and column counts. The resulting counters and per-PE map are also compared with
the memoized dataset (extra validation).

    .venv/bin/python experiments/study128/traces.py
"""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np  # noqa: E402

from configs import BASELINE  # noqa: E402
from run_study import DEFAULT_OUT, compose_pe, load_cache  # noqa: E402
from waves import compose, model_config, wave_stats  # noqa: E402
from systolic import Gemm, Simulator  # noqa: E402

CASES = [
    ("aligned", (128, 128, 128), "Exactly one full 128x128 tile, one full 128-row wave"),
    ("m_tail", (129, 128, 128), "One extra M row creates a second 1-row wave"),
    ("k_tail", (128, 129, 128), "One extra K creates a 1-deep K tile (127 idle rows)"),
    ("n_tail", (128, 128, 129), "One extra N creates a 1-wide N tile (127 idle columns)"),
    ("skinny", (1024, 128, 8), "Long M stream, only 8 of 128 columns used"),
    ("small_m_wide", (8, 256, 512), "Decode-like: 8 rows across 4 N tiles x 2 K tiles"),
    ("irregular", (197, 300, 71), "Tails on all three axes"),
]


def run_case(case):
    name, shape, _ = case
    out = DEFAULT_OUT / "traces"
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"trace_{name}_M{shape[0]}_K{shape[1]}_N{shape[2]}.jsonl"
    with path.open("w", encoding="utf-8") as handle:
        def on_cycle(rec):
            active = rec.pop("active_pes")
            rec["active_rows"] = len({r for r, _ in active})
            rec["active_cols"] = len({c for _, c in active})
            handle.write(json.dumps(rec, separators=(",", ":")) + "\n")
        result = Simulator(model_config(BASELINE)).run(Gemm(*shape), on_cycle=on_cycle,
                                                        detailed_trace=True)
    pe = np.array(result["pe_mac_counts"], dtype=np.int64)
    np.save(out / f"pe_counts_{name}.npy", pe)
    return name, shape, result["summary"], pe, path.name


def main():
    _, cache = load_cache(DEFAULT_OUT, BASELINE)
    stats = {}
    report = []
    with ProcessPoolExecutor(max_workers=4) as pool:
        for (name, shape, summary, pe, fname), case in zip(pool.map(run_case, CASES), CASES):
            needed = [k for k in __import__("waves").wave_frequencies(BASELINE, *shape)]
            for k in needed:
                stats.setdefault(k, wave_stats(cache[k], BASELINE))
            composed = compose(BASELINE, *shape, cache, stats)
            mismatches = [k for k, v in summary.items() if k in composed and composed[k] != v]
            pe_ok = bool(np.array_equal(pe.ravel(), compose_pe(BASELINE, shape, cache)))
            trace_lines = sum(1 for _ in (DEFAULT_OUT / "traces" / fname).open())
            report.append(dict(case=name, M=shape[0], K=shape[1], N=shape[2], description=case[2],
                               trace_file=f"traces/{fname}", pe_map_file=f"traces/pe_counts_{name}.npy",
                               cycles=summary["cycles"], trace_records=trace_lines,
                               mac_utilization=summary["mac_utilization"],
                               counter_mismatches_vs_cached=mismatches,
                               pe_counts_match_cached=pe_ok,
                               status="pass" if not mismatches and pe_ok and trace_lines == summary["cycles"]
                               else "FAIL"))
            print(report[-1], flush=True)
    (DEFAULT_OUT / "traces" / "traces_index.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
