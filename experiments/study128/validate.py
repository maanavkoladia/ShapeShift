"""Validation suite for the 128x128 study dataset.

    .venv/bin/python experiments/study128/validate.py

Checks, per configuration:
  coverage / uniqueness, MAC + output + boundary-word conservation, utilization
  bounds, capacity-breakdown closure, raw per-wave per-PE counter integrity,
  exact tile counting vs. model loop enumeration, cached-vs-direct full GEMMs
  (all counters + every PE), manifest hashes, a read-only cross-check against
  the prior 64x64 dataset, and the original register-model audit.
Writes <out>/validation/validation_report.json. Exits nonzero on any failure.
"""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from configs import BASELINE, all_configs  # noqa: E402
from run_study import DEFAULT_OUT, ROOT, check_against_direct, decode, load_cache, sha256  # noqa: E402
from waves import wave_frequencies, wave_keys, wave_stats  # noqa: E402
from workloads import workloads_for  # noqa: E402

INTS = {"array_rows", "array_cols", "wave_rows", "physical_pes", "a_buffer_words_required",
        "out_buffer_words_required", "M", "K", "N", "cycles", "preload_cycles", "execution_cycles",
        "waves", "useful_macs", "weights_in", "activations_in", "partial_outputs", "final_outputs",
        "distinct_waves", "m_waves", "k_tiles", "n_tiles", "m_tail", "k_tail", "n_tail",
        "capacity_pe_cycles", "cap_useful_macs", "cap_preload_idle", "cap_spatial_unused_rows",
        "cap_spatial_unused_cols", "cap_exec_temporal_idle", "pes_ever_active", "max_pe_macs",
        "min_nonzero_pe_macs"}
FLOATS = {"mac_utilization", "execution_mac_utilization", "mean_active_pes_per_cycle",
          "mean_wave_active_pes", "max_pe_utilization"}


def read_csv(path):
    with Path(path).open(newline="", encoding="utf-8") as handle:
        rows = []
        for raw in csv.DictReader(handle):
            rows.append({k: int(v) if k in INTS else float(v) if k in FLOATS else v
                         for k, v in raw.items()})
        return rows


def direct_cases(cfg):
    w, R, C = cfg.wave_rows, cfg.rows, cfg.cols
    cases = [(1, 1, 1), (w + 3, R + 5, C + 7), (2 * w, 2 * R, C), (197, 300, 71)]
    if cfg == BASELINE:
        cases += [(1, 128, 1), (256, 128, 256), (200, 128, 77), (128, 4096, 129),
                  (197, 768, 768), (12544, 147, 64)]
    return cases


def _direct_job(args):
    cfg, shape = args
    _, cache = load_cache(DEFAULT_OUT, cfg)
    keys = wave_frequencies(cfg, *shape)
    missing = [k for k in keys if k not in cache]
    if missing:  # measure validation-only waves in memory (not added to the dataset cache)
        from waves import measure_wave
        for k in missing:
            cache[k] = measure_wave((cfg.rows, cfg.cols, cfg.wave_rows, k))
    stats = {k: wave_stats(cache[k], cfg) for k in keys}
    return check_against_direct(cfg, shape, cache, stats)


def check_config(cfg, failures):
    path = DEFAULT_OUT / "csv" / f"gemm_{cfg.name}.csv"
    rows = read_csv(path)
    expected = workloads_for(cfg, BASELINE)
    keys = [(r["M"], r["K"], r["N"]) for r in rows]
    rep = {"config": cfg.name, "csv": str(path.relative_to(ROOT)), "rows": len(rows)}

    def fail(msg):
        failures.append(f"{cfg.name}: {msg}")

    if len(set(keys)) != len(keys):
        fail("duplicate GEMM rows")
    if set(keys) != {w.key for w in expected}:
        fail("coverage mismatch vs workload definition")
    if cfg == BASELINE:
        grid = {(r["M"], r["N"]) for r in rows if r["K"] == 128 and 1 <= r["M"] <= 256 and 1 <= r["N"] <= 256}
        rep["mn_grid_points"] = len(grid)
        if len(grid) != 256 * 256:
            fail("M,N grid incomplete")
    bad = Counter()
    for r in rows:
        M, K, N = r["M"], r["K"], r["N"]
        R, C, W = r["array_rows"], r["array_cols"], r["wave_rows"]
        mw, kt, nt = -(-M // W), -(-K // R), -(-N // C)
        checks = {
            "config_fields": (R, C, W) == (cfg.rows, cfg.cols, cfg.wave_rows),
            "mac_conservation": r["useful_macs"] == M * K * N,
            "final_output_conservation": r["final_outputs"] == M * N,
            "partial_output_conservation": r["partial_outputs"] == M * N * kt,
            "weights_in_conservation": r["weights_in"] == K * N * mw,
            "activations_in_conservation": r["activations_in"] == M * K * nt,
            "wave_count": r["waves"] == mw * kt * nt,
            "cycle_split": r["cycles"] == r["preload_cycles"] + r["execution_cycles"],
            "preload_per_wave": r["preload_cycles"] == R * r["waves"],
            "util_bounds": 0 < r["mac_utilization"] <= r["execution_mac_utilization"] <= 1,
            "util_definition": abs(r["mac_utilization"] - r["useful_macs"] / (R * C * r["cycles"])) < 1e-12,
            "capacity_closure": r["capacity_pe_cycles"] == R * C * r["cycles"] == sum(
                r[k] for k in ("cap_useful_macs", "cap_preload_idle", "cap_spatial_unused_rows",
                               "cap_spatial_unused_cols", "cap_exec_temporal_idle")),
            "capacity_nonnegative": min(r[k] for k in r if k.startswith("cap_")) >= 0,
            "per_pe_sum": r["per_pe_sum_check"] == "True",
            "per_pe_bounds": 0 < r["max_pe_utilization"] <= 1 and r["pes_ever_active"] <= R * C,
        }
        for name, ok in checks.items():
            if not ok:
                bad[name] += 1
    rep["row_invariant_failures"] = dict(bad)
    if bad:
        fail(f"row invariants failed: {dict(bad)}")

    # Raw per-wave per-PE integrity.
    _, cache = load_cache(DEFAULT_OUT, cfg)
    wbad = Counter()
    for (mt, kt, nt), record in cache.items():
        s = record["summary"]
        counts = decode(record, cfg.pes).reshape(cfg.rows, cfg.cols)
        nonzero = counts > 0
        ok = {
            "length": counts.size == cfg.pes,
            "sum_equals_macs": int(counts.sum()) == s["useful_macs"] == mt * kt * nt,
            "bounded_by_cycles": int(counts.max()) <= s["cycles"],
            "active_region_is_kt_by_nt": nonzero[:kt, :nt].all() and not nonzero[kt:, :].any()
                                         and not nonzero[:, nt:].any(),
            "each_active_pe_does_mt_macs": bool((counts[nonzero] == mt).all()),
            "single_wave": s["waves"] == 1 and s["shape"] == {"m": mt, "k": kt, "n": nt},
            "config_match": s["config"]["rows"] == cfg.rows and s["config"]["cols"] == cfg.cols
                            and s["config"]["wave_rows"] == cfg.wave_rows,
        }
        for name, good in ok.items():
            if not good:
                wbad[name] += 1
    rep["wave_records"] = len(cache)
    rep["wave_record_failures"] = dict(wbad)
    if wbad:
        fail(f"raw wave integrity failed: {dict(wbad)}")

    # Exact tile counting == model loop enumeration (comparison set on every config).
    from workloads import comparison_workloads
    enum_bad = 0
    for w in comparison_workloads():
        if wave_frequencies(cfg, *w.key) != dict(Counter(wave_keys(cfg, *w.key))):
            enum_bad += 1
    rep["tile_count_vs_enumeration_failures"] = enum_bad
    if enum_bad:
        fail("tile counting differs from enumeration")
    return rep, {(r["M"], r["K"], r["N"]): r for r in rows}


def prior_cross_check(rows64):
    """Read-only: the 64x64_w128 comparison rows vs. the prior study's CSV."""
    prior = {}
    with (ROOT / "results/baseline64/gemm_utilization_64x64.csv").open(newline="") as handle:
        for raw in csv.DictReader(handle):
            prior[(int(raw["M"]), int(raw["K"]), int(raw["N"]))] = raw
    shared = sorted(set(prior) & set(rows64))
    mism = []
    for key in shared:
        for f in ("cycles", "execution_cycles", "preload_cycles", "waves", "useful_macs",
                  "weights_in", "activations_in", "partial_outputs", "final_outputs"):
            if int(prior[key][f]) != rows64[key][f]:
                mism.append((key, f))
    return {"shared_shapes": len(shared), "mismatches": mism,
            "status": "pass" if not mism else "FAIL"}


def main():
    out = DEFAULT_OUT
    failures, reports, lookups = [], [], {}
    manifest = json.loads((out / "manifest.json").read_text())
    if manifest["simulator_sha256"] != sha256(ROOT / "systolic/model.py"):
        failures.append("simulator hash differs from manifest")
    for cfg in all_configs():
        rep, lookup = check_config(cfg, failures)
        if manifest["csv_sha256"].get(cfg.name) != sha256(out / "csv" / f"gemm_{cfg.name}.csv"):
            failures.append(f"{cfg.name}: CSV hash differs from manifest")
        reports.append(rep)
        lookups[cfg.name] = lookup
        print(f"checked {cfg.name}: {rep['rows']} rows, {rep['wave_records']} waves", flush=True)

    jobs = [(cfg, shape) for cfg in all_configs() for shape in direct_cases(cfg)]
    with ProcessPoolExecutor(max_workers=4) as pool:
        direct = list(pool.map(_direct_job, jobs))
    for d in direct:
        if d["status"] != "pass":
            failures.append(f"direct-vs-cached failed: {d}")
    print(f"direct-vs-cached: {sum(d['status'] == 'pass' for d in direct)}/{len(direct)} pass", flush=True)

    prior = prior_cross_check(lookups["64x64_w128"])
    if prior["status"] != "pass":
        failures.append("prior 64x64 cross-check mismatch")
    audit = subprocess.run([sys.executable, "-m", "scripts.checks.verify_model"], cwd=ROOT,
                           capture_output=True, text=True)
    if audit.returncode != 0:
        failures.append("Register-model audit failed")
    traces_index = out / "traces" / "traces_index.json"
    traces = json.loads(traces_index.read_text()) if traces_index.exists() else None
    if traces and any(t["status"] != "pass" for t in traces):
        failures.append("trace direct-vs-cached mismatch")

    report = {"status": "pass" if not failures else "FAIL", "failures": failures,
              "manifest_status": manifest["status"],
              "per_config": reports, "direct_vs_cached": direct,
              "direct_vs_cached_summary": {"cases": len(direct),
                                           "configs": len({d["config"] for d in direct}),
                                           "passed": sum(d["status"] == "pass" for d in direct)},
              "prior_64x64_cross_check": prior,
              "verify_model_stdout": audit.stdout.splitlines(),
              "traces_direct_check": None if traces is None else
                  [{k: t[k] for k in ("case", "M", "K", "N", "status")} for t in traces]}
    (out / "validation" / "validation_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: report[k] for k in ("status", "failures", "direct_vs_cached_summary",
                                             "prior_64x64_cross_check")}, indent=2))
    sys.exit(0 if not failures else 1)


if __name__ == "__main__":
    main()
