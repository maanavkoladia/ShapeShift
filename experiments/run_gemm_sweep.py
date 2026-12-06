"""One-command sweep, resumable measured-wave cache, analysis, and plots.

python experiments/run_gemm_sweep.py --workers 8
python experiments/run_gemm_sweep.py --direct  # uncached original full runs
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from systolic import Gemm, Simulator
from measured_waves import CONFIG, compose, measure_wave, validate_composition, wave_keys
from workloads import workloads


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,default=min(8,os.cpu_count() or 1))
    parser.add_argument("--output-dir",type=Path,default=ROOT/"results/baseline64")
    parser.add_argument("--direct",action="store_true",help="Run every full GEMM without memoization (much slower)")
    parser.add_argument("--skip-plots",action="store_true")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")
    out = args.output_dir.resolve()
    out.mkdir(parents=True,exist_ok=True)
    start = time.perf_counter()
    source_hash = hashlib.sha256((ROOT/"systolic/model.py").read_bytes()).hexdigest()
    identity = {"simulator_sha256":source_hash,"rows":64,"cols":64,"wave_rows":128,
                "cache_schema":1}
    identity_path = out/"wave_cache_identity.json"
    if identity_path.exists() and json.loads(identity_path.read_text()) != identity:
        raise RuntimeError("Cache belongs to a different model/configuration; use a new output directory")
    identity_path.write_text(json.dumps(identity,indent=2)+"\n")
    cache_path = out/"measured_waves.jsonl"
    cache = {}
    if cache_path.exists():
        with cache_path.open() as handle:
            for line in handle:
                record = json.loads(line)
                cache[tuple(record["key"])] = record
    before = set(cache)
    validation = validate_composition(cache)
    (out/"composition_validation.json").write_text(json.dumps(validation,indent=2)+"\n")
    cases = workloads()
    keys = sorted({key for w in cases for key in wave_keys(w.m,w.k,w.n)})
    missing = [key for key in keys if key not in cache]
    print(f"GEMMs={len(cases):,}; distinct waves={len(keys):,}; remaining waves={len(missing):,}",flush=True)
    with cache_path.open("a",encoding="utf-8") as handle:
        for key in sorted(set(cache)-before):
            handle.write(json.dumps(cache[key])+"\n")
        handle.flush()
        if not args.direct:
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                for index,record in enumerate(pool.map(measure_wave,missing,chunksize=8),1):
                    cache[tuple(record["key"])] = record
                    handle.write(json.dumps(record)+"\n")
                    if index%128 == 0 or index == len(missing):
                        handle.flush()
                        print(f"Measured {index:,}/{len(missing):,} new waves; elapsed {time.perf_counter()-start:.1f}s",flush=True)
    rows = []
    for w in cases:
        if args.direct:
            summary = Simulator(CONFIG).run(Gemm(w.m,w.k,w.n))["summary"]
        else:
            summary,_ = compose(w.m,w.k,w.n,cache)
        # Derived capacity counters are explicitly algebraic identities of measured
        # simulator counters, not invented activity or predicted execution time.
        capacity = 4096*summary["cycles"]
        record = dict(M=w.m,K=w.k,N=w.n,array_rows=64,array_cols=64,wave_rows=128,
                      categories=";".join(sorted(w.categories)),labels=";".join(sorted(w.labels)),
                      measurement_method="direct" if args.direct else "memoized_exact_waves")
        for key in ["cycles","execution_cycles","preload_cycles","waves","useful_macs",
                    "mac_utilization","execution_mac_utilization","weights_in","activations_in",
                    "partial_outputs","final_outputs"]:
            record[key] = summary[key]
        record.update(physical_pes=4096,available_pe_cycles=capacity,
                      idle_pe_cycles=capacity-summary["useful_macs"],
                      mean_active_pes=summary["useful_macs"]/summary["cycles"],
                      mean_idle_pes=4096-summary["useful_macs"]/summary["cycles"],
                      cycles_per_mac=summary["cycles"]/summary["useful_macs"])
        rows.append(record)
    csv_path = out/"gemm_utilization_64x64.csv"
    with csv_path.open("w",newline="",encoding="utf-8") as handle:
        writer = csv.DictWriter(handle,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    manifest = {**identity,"python":platform.python_version(),"platform":platform.platform(),
                "unique_gemms":len(rows),"distinct_required_waves":len(keys),
                "workers":args.workers,"method":rows[0]["measurement_method"],
                "boundary_K":[64,256,768],"boundary_M_N":[1,128],
                "elapsed_seconds_before_analysis":time.perf_counter()-start,
                "csv_sha256":hashlib.sha256(csv_path.read_bytes()).hexdigest(),
                "experiment_source_sha256":{p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in sorted(Path(__file__).parent.glob("*.py"))}}
    (out/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    from analyze_results import analyze
    analyze(csv_path)
    if not args.skip_plots:
        from plot_results import plot
        plot(csv_path)
    print(f"Completed {len(rows):,} unique GEMMs: {csv_path}",flush=True)


if __name__ == "__main__":
    main()
