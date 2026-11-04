"""128x128 ShapeShift data-collection study: resumable measured-wave sweep + CSVs.

    .venv/bin/python experiments/study128/run_study.py            # measure + compose
    .venv/bin/python experiments/study128/run_study.py --compose-only

Every distinct wave of every requested GEMM on every configuration is run cycle
by cycle through the unmodified simulator. Raw results are appended to
<out>/waves/<config>.jsonl, so the sweep can be interrupted and resumed. GEMM
rows are written only for configurations whose required waves are all present.
"""
import argparse
import csv
from functools import lru_cache
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import platform
import sys
import time
import zlib
import base64

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402

from configs import (A_BUFFER_BUDGET_WORDS, BASELINE, OUT_BUFFER_BUDGET_WORDS,  # noqa: E402
                     STUDIES, all_configs, config_studies)
from systolic import Gemm, Simulator  # noqa: E402
from waves import (PE_FIELD, compose, measure_wave, model_config, wave_frequencies,  # noqa: E402
                   wave_keys, wave_stats)
from workloads import baseline_workloads, comparison_workloads, workloads_for  # noqa: E402

DEFAULT_OUT = ROOT / "results_study128"
CACHE_SCHEMA = 1


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def simulator_hash():
    return sha256(ROOT / "systolic/model.py")


def identity(cfg):
    return {"simulator_sha256": simulator_hash(), "rows": cfg.rows, "cols": cfg.cols,
            "wave_rows": cfg.wave_rows, "cache_schema": CACHE_SCHEMA}


def load_cache(out, cfg):
    """Load a config's wave cache, truncating one incomplete trailing line if present."""
    wdir = out / "waves"
    wdir.mkdir(parents=True, exist_ok=True)
    ident_path = wdir / f"{cfg.name}.identity.json"
    ident = identity(cfg)
    if ident_path.exists() and json.loads(ident_path.read_text()) != ident:
        raise RuntimeError(f"{ident_path} belongs to a different simulator/config; use a new output dir")
    ident_path.write_text(json.dumps(ident, indent=2) + "\n")
    path = wdir / f"{cfg.name}.jsonl"
    cache = {}
    if path.exists():
        data = path.read_bytes()
        good = 0
        for line in data.splitlines(keepends=True):
            if not line.endswith(b"\n"):
                break
            record = json.loads(line)
            if record["config"] != [cfg.rows, cfg.cols, cfg.wave_rows]:
                raise RuntimeError("Wave record from another config")
            cache[tuple(record["key"])] = record
            good += len(line)
        if good != len(data):
            print(f"[{cfg.name}] truncating incomplete trailing cache line", flush=True)
            with path.open("r+b") as handle:
                handle.truncate(good)
    return path, cache


def precheck_cases(cfg):
    """Small multi-wave GEMMs with M, K and N tails, run before memoized measuring."""
    return [(1, 1, 1), (cfg.wave_rows + 1, 2, 3), (3, cfg.rows + 1, cfg.cols + 1),
            (2 * cfg.wave_rows + 1, cfg.rows + 1, 2)]


def check_against_direct(cfg, shape, cache, stats):
    """Compare composed counters + every PE count with an uncached original full run."""
    direct = Simulator(model_config(cfg)).run(Gemm(*shape))
    composed = compose(cfg, *shape, cache, stats)
    mismatches = [name for name, value in direct["summary"].items()
                  if name in composed and composed[name] != value]
    flat = np.array([v for row in direct["pe_mac_counts"] for v in row], dtype=np.int64)
    pe_ok = bool(np.array_equal(flat, compose_pe(cfg, shape, cache)))
    enum_ok = dict(wave_frequencies(cfg, *shape)) == dict(__import__("collections").Counter(wave_keys(cfg, *shape)))
    return {"config": cfg.name, "M": shape[0], "K": shape[1], "N": shape[2],
            "cycles": direct["summary"]["cycles"], "counter_mismatches": mismatches,
            "all_pe_counts_match": pe_ok, "tile_count_matches_enumeration": enum_ok,
            "status": "pass" if (not mismatches and pe_ok and enum_ok) else "FAIL"}


# --------------------------------------------------------------- per-PE helpers
def decode(record, pes):
    return np.frombuffer(zlib.decompress(base64.b64decode(record[PE_FIELD])), dtype="<u4")


def compose_pe(cfg, shape, cache, decoder=None):
    total = np.zeros(cfg.pes, dtype=np.int64)
    for key, rep in wave_frequencies(cfg, *shape).items():
        arr = decoder(key) if decoder else decode(cache[key], cfg.pes)
        total += rep * arr.astype(np.int64)
    return total


def measure_missing(out, configs, workers, deadline):
    """Measure every missing wave across configs. Returns True when complete."""
    jobs, files, caches = [], {}, {}
    for cfg in configs:
        path, cache = load_cache(out, cfg)
        caches[cfg] = cache
        files[cfg] = path
        needed = sorted({key for w in workloads_for(cfg, BASELINE)
                         for key in wave_frequencies(cfg, w.m, w.k, w.n)})
        for shape in precheck_cases(cfg):
            needed.extend(wave_frequencies(cfg, *shape))
        missing = sorted({k for k in needed if k not in cache},
                         key=lambda k: -(k[0] + cfg.rows + k[2]) * cfg.rows * k[2])
        print(f"[{cfg.name}] required waves={len(set(needed)):,} cached={len(cache):,} "
              f"missing={len(missing):,}", flush=True)
        jobs.extend((cfg.rows, cfg.cols, cfg.wave_rows, key) for key in missing)
    if not jobs:
        return True, caches
    # Cost proxy for ETA only: inner-loop iterations of the model (rows*nt per cycle).
    cost = lambda j: (j[3][0] + 2 * j[0] + j[3][2]) * j[0] * j[3][2]  # noqa: E731
    total_cost, done_cost = sum(map(cost, jobs)), 0
    by_cfg = {(c.rows, c.cols, c.wave_rows): c for c in configs}
    handles = {cfg: files[cfg].open("a", encoding="utf-8") for cfg in configs}
    start = last = time.time()
    complete = True
    ctx = mp.get_context("fork")
    with ctx.Pool(workers) as pool:
        try:
            for index, record in enumerate(pool.imap_unordered(measure_wave, jobs, chunksize=1), 1):
                cfg = by_cfg[tuple(record["config"])]
                key = tuple(record["key"])
                caches[cfg][key] = record
                handles[cfg].write(json.dumps(record) + "\n")
                handles[cfg].flush()
                done_cost += cost((cfg.rows, cfg.cols, cfg.wave_rows, key))
                now = time.time()
                if now - last > 60 or index == len(jobs):
                    frac = done_cost / total_cost
                    eta = (now - start) * (1 - frac) / frac if frac else float("nan")
                    msg = (f"progress waves={index:,}/{len(jobs):,} work={100 * frac:.1f}% "
                           f"elapsed={(now - start) / 60:.1f}min eta~{eta / 60:.1f}min")
                    print(msg, flush=True)
                    (out / "progress.txt").write_text(msg + "\n")
                    last = now
                if deadline and now > deadline:
                    print("Time budget reached; stopping with resumable partial cache", flush=True)
                    complete = False
                    pool.terminate()
                    break
        finally:
            for h in handles.values():
                h.close()
    return complete, caches


CSV_FIELDS = None


def compose_config(out, cfg, cache):
    stats = {key: wave_stats(rec, cfg) for key, rec in cache.items()}

    @lru_cache(maxsize=4096)
    def decoder(key):
        return decode(cache[key], cfg.pes)

    rows = []
    cases = workloads_for(cfg, BASELINE)
    for w in cases:
        t = compose(cfg, w.m, w.k, w.n, cache, stats)
        pe = compose_pe(cfg, w.key, cache, decoder)
        cap = cfg.pes * t["cycles"]
        nz = pe[pe > 0]
        rec = dict(config=cfg.name, array_rows=cfg.rows, array_cols=cfg.cols, wave_rows=cfg.wave_rows,
                   physical_pes=cfg.pes, a_buffer_words_required=cfg.a_buffer_words,
                   out_buffer_words_required=cfg.out_buffer_words,
                   M=w.m, K=w.k, N=w.n,
                   categories=";".join(sorted(w.categories)), labels=";".join(sorted(w.labels)),
                   measurement_method="memoized_exact_waves")
        for name in ("cycles", "preload_cycles", "execution_cycles", "waves", "useful_macs",
                     "mac_utilization", "execution_mac_utilization", "weights_in",
                     "activations_in", "partial_outputs", "final_outputs"):
            rec[name] = t[name]
        rec.update(
            distinct_waves=t["distinct_waves"],
            m_waves=-(-w.m // cfg.wave_rows), k_tiles=-(-w.k // cfg.rows), n_tiles=-(-w.n // cfg.cols),
            m_tail=w.m % cfg.wave_rows, k_tail=w.k % cfg.rows, n_tail=w.n % cfg.cols,
            capacity_pe_cycles=cap,
            cap_useful_macs=t["cap_useful_macs"], cap_preload_idle=t["cap_preload_idle"],
            cap_spatial_unused_rows=t["cap_spatial_unused_rows"],
            cap_spatial_unused_cols=t["cap_spatial_unused_cols"],
            cap_exec_temporal_idle=t["cap_exec_temporal_idle"],
            mean_active_pes_per_cycle=t["useful_macs"] / t["cycles"],
            mean_wave_active_pes=t["mean_wave_active_pes"],
            pes_ever_active=int(nz.size), max_pe_macs=int(pe.max()),
            min_nonzero_pe_macs=int(nz.min()) if nz.size else 0,
            max_pe_utilization=float(pe.max()) / t["cycles"],
            per_pe_sum_check=int(pe.sum()) == t["useful_macs"])
        rows.append(rec)
    path = out / "csv" / f"gemm_{cfg.name}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"[{cfg.name}] wrote {len(rows):,} GEMM rows -> {path.relative_to(ROOT)}", flush=True)
    return path, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--max-minutes", type=float, default=0, help="0 = no limit")
    parser.add_argument("--compose-only", action="store_true")
    args = parser.parse_args()
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    configs = all_configs()
    t0 = time.time()

    # 1. Gate: memoization must reproduce uncached original full runs on every config.
    pre = []
    for cfg in configs:
        path, cache = load_cache(out, cfg)
        with path.open("a", encoding="utf-8") as handle:
            for shape in precheck_cases(cfg):
                for key in wave_frequencies(cfg, *shape):
                    if key not in cache:
                        cache[key] = measure_wave((cfg.rows, cfg.cols, cfg.wave_rows, key))
                        handle.write(json.dumps(cache[key]) + "\n")
        stats = {key: wave_stats(cache[key], cfg) for key in cache}
        for shape in precheck_cases(cfg):
            report = check_against_direct(cfg, shape, cache, stats)
            pre.append(report)
            if report["status"] != "pass":
                raise RuntimeError(f"Memoization precheck failed: {report}")
    (out / "validation").mkdir(exist_ok=True)
    (out / "validation" / "precheck_cached_vs_direct.json").write_text(json.dumps(pre, indent=2) + "\n")
    print(f"Precheck passed: {len(pre)} uncached full GEMMs across {len(configs)} configs", flush=True)

    # 2. Measure all missing waves (resumable).
    complete, caches = True, {}
    if not args.compose_only:
        deadline = t0 + 60 * args.max_minutes if args.max_minutes else 0
        complete, caches = measure_missing(out, configs, args.workers, deadline)
    # Reload from disk (includes precheck waves written by load/measure).
    status = {}
    csv_paths = {}
    for cfg in configs:
        _, cache = load_cache(out, cfg)
        needed = {key for w in workloads_for(cfg, BASELINE) for key in wave_frequencies(cfg, w.m, w.k, w.n)}
        missing = needed - cache.keys()
        status[cfg.name] = {"required_waves": len(needed), "missing_waves": len(missing)}
        if missing:
            complete = False
            continue
        path, _ = compose_config(out, cfg, cache)
        csv_paths[cfg.name] = path

    manifest = {
        "study": "ShapeShift 128x128 data collection",
        "status": "complete" if complete else "partial",
        "simulator_path": "systolic/model.py",
        "simulator_sha256": simulator_hash(),
        "measurement_method": "memoized_exact_waves (each distinct wave run by the unmodified "
                              "Simulator; GEMM counters are sums of measured wave counters)",
        "baseline": BASELINE.name,
        "configs": [{"name": c.name, "rows": c.rows, "cols": c.cols, "wave_rows": c.wave_rows,
                     "pes": c.pes, "a_buffer_words_required": c.a_buffer_words,
                     "out_buffer_words_required": c.out_buffer_words,
                     "studies": config_studies(c),
                     "workload_set": "baseline" if c == BASELINE else "comparison",
                     **status[c.name]} for c in configs],
        "studies": {k: [c.name for c in v] for k, v in STUDIES.items()},
        "buffer_policy": {
            "fixed_wave": {"wave_rows": BASELINE.wave_rows},
            "fixed_buffer": {"a_input_budget_words": A_BUFFER_BUDGET_WORDS,
                             "output_budget_words": OUT_BUFFER_BUDGET_WORDS,
                             "rule": "wave_rows = min(A_budget // rows, out_budget // cols)",
                             "units": "words = one A element / one output accumulator element; no bit width assumed"}},
        "workloads": {"baseline_unique_gemms": len(baseline_workloads()),
                      "comparison_unique_gemms": len(comparison_workloads()),
                      "mn_grid": "M,N = 1..256 at K=128 (65,536 points, no interpolation)"},
        "python": platform.python_version(), "numpy": np.__version__, "platform": platform.platform(),
        "workers": args.workers,
        "elapsed_seconds_this_invocation": round(time.time() - t0, 1),
        "csv_sha256": {k: sha256(p) for k, p in csv_paths.items()},
        "wave_cache_sha256": {c.name: sha256(out / "waves" / f"{c.name}.jsonl") for c in configs},
        "experiment_source_sha256": {p.name: sha256(p) for p in sorted(HERE.glob("*.py"))},
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Manifest status: {manifest['status']}", flush=True)


if __name__ == "__main__":
    main()
