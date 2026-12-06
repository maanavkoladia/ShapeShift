"""Four isolated experiments: RTL timing, planning gates, accumulation, prefetch.

Never writes to rtl/. Frozen input snapshots and hashes make concurrent RTL
development independent of this study. Hardware extensions are analytical.
"""
import argparse
import ast
import csv
from dataclasses import asdict, replace
from hashlib import sha256
import json
from math import ceil, exp, log
from pathlib import Path
from random import Random
from statistics import median
from time import perf_counter, perf_counter_ns

from scripts import REPO_ROOT
from scripts.benchmarks.benchmark_generalization import decoder_layers, heuristic_score, vgg16_layers
from scripts.benchmarks.benchmark_learned import execution_cost
from systolic.budget_planner import BudgetPlanner, PreparedRequest, path_cycles, quick_path
from systolic.fabric import Fabric, FabricConfig, measured_wave
from systolic.fast_scheduler import optimal_plans_fast
from systolic.learned_cost import CyclePredictor
from systolic.rtl_cost import GEOMETRIES, Options, estimate, rounds

ROOT = REPO_ROOT
MODES = dict(combined="combined", row="split_rows", col="split_cols", four="split_four", fixed="combined")
SEQUENCES = {
    "mixed": [(16,8,8),(16,8,2),(16,2,8),(13,5,7),(8,4,8)],
    "decode": [(2,8,8),(1,8,16),(2,16,8),(1,8,8)],
    "prefill": [(32,8,8),(32,8,16),(32,16,8),(24,4,12)],
    "alternating": [(16,2,8),(4,8,4)]*3,
    "deep_k": [(1,64,8),(8,64,8),(16,64,16),(7,33,9)],
    "tails": [(3,9,5),(13,17,7),(17,15,13),(5,31,3)],
}


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def snapshot(output):
    dest = output / "inputs"
    dest.mkdir(parents=True, exist_ok=True)
    sources = {
        "ports.csv": "rtl/study/results/port_sweep.csv",
        "replay.csv": "rtl/study/results/replay.csv",
        "rtl_profiles.json": "rtl/build/study/profile_config/results.json",
        "predictor.json": "results_cnn_mapping/cycle_predictor.json",
    }
    for name, source in sources.items():
        target = dest/name
        if not target.exists():
            original = ROOT/source
            data = original.read_bytes()
            if sha256(data).hexdigest() != digest(original):
                raise RuntimeError(f"Concurrent write to {source}; retry snapshot")
            target.write_bytes(data)
    return {name: dict(original=source, sha256=digest(dest/name)) for name, source in sources.items()}


def timing_validation(output):
    rows, index = [], {}
    for row in csv.DictReader((output/"inputs/ports.csv").open()):
        shape = tuple(map(int, row["shape"].split()[1].split("x")))
        mode = MODES[row["variant"].split("+")[0]]
        options = Options(float(row["P"]), int(row["W"]), "+mc" in row["variant"])
        predicted = estimate(shape, mode, options=options)
        rows.append(dict(corpus="port_sweep", case=f"{row['shape']}|{row['variant']}|{row['P']}|{row['W']}",
                         predicted=predicted["cycles"], measured=int(row["total"]),
                         error=predicted["cycles"]-int(row["total"])))
    saved = json.loads((output/"inputs/rtl_profiles.json").read_text())
    if not saved["pass"] or saved["failures"]:
        raise RuntimeError("Source RTL regression failed")
    for case in saved["cases"]:
        _, shape, mode, mapping, p, w, mc = case["name"].split("|")
        shape = ast.literal_eval(shape)
        options = Options(float(p[1:]), int(w[1:]), bool(int(mc[2:])))
        predicted = estimate(shape, MODES[mode], mapping, options)
        measured = case["breakdown"]["total"]
        index[shape, MODES[mode], mapping, options] = measured
        rows.append(dict(corpus="replay_shapes", case=case["name"], predicted=predicted["cycles"],
                         measured=measured, error=predicted["cycles"]-measured))
    write_csv(output/"rtl_validation.csv", rows)
    # Whole sequences scored from independent measured per-GEMM RTL profiles.
    # These are composed measurements, not newly simulated RTL sequence runs.
    comparisons = []
    for name, shapes in list(SEQUENCES.items())[:4]:
        for p, w in ((2,8),(8,8),(1,2)):
            for mc in (False, True):
                options = Options(p,w,mc)
                measured = [{f"{mode}/{mp}": index[shape,mode,mp,options]
                             for mode in GEOMETRIES for mp in ("balanced","python")} for shape in shapes]
                predicted = [{f"{mode}/{mp}": estimate(shape,mode,mp,options)["cycles"]
                              for mode in GEOMETRIES for mp in ("balanced","python")} for shape in shapes]
                # Preserve the published 1-cycle transition objective. Actual
                # study switches overlap loading; separately report execution.
                path = optimal_plans_fast(predicted,1)
                oracle = optimal_plans_fast(measured,1)
                cycles = execution_cost(path,measured,1)[0]
                optimum = execution_cost(oracle,measured,1)[0]
                fixed_legacy = sum(table["combined/balanced"] for table in measured)
                fixed = sum(min(v for k,v in table.items() if k.startswith("combined/")) for table in measured)
                comparisons.append(dict(workload=name,P=p,W=w,multicast=mc,fixed=fixed,
                                        fixed_legacy=fixed_legacy,
                                        selected=cycles,oracle=optimum,speedup=fixed/cycles,
                                        path=";".join(path),oracle_gap=cycles/optimum-1))
    write_csv(output/"rtl_scheduling.csv", comparisons)
    return dict(cases=len(rows), exact=sum(r["error"]==0 for r in rows),
                worst_error=max(abs(r["error"]) for r in rows),
                schedule_cases=len(comparisons), oracle_matches=sum(r["selected"]==r["oracle"] for r in comparisons))


def hardware_experiments(output):
    rows, sensitivity = [], []
    variants = {"stream": (False,False,False), "accumulate": (True,False,False),
                "prefetch": (False,True,False), "both": (True,True,False),
                "accumulate_forward": (True,False,True), "both_forward": (True,True,True)}
    rng = Random(382)
    workloads = dict(SEQUENCES)
    workloads["random_seed382"] = [tuple(rng.randint(1,lim) for lim in (40,80,24)) for _ in range(32)]
    for name, shapes in workloads.items():
        for p,w in ((1,2),(2,8),(8,8),(16,1),(16,16)):
            for mc in (False,True):
                for variant,(acc,db,forward) in variants.items():
                    opt = Options(p,w,mc,acc,db,stream_final=forward)
                    tables = [{f"{mode}/{mp}": estimate(s,mode,mp,opt) for mode in GEOMETRIES
                               for mp in ("balanced","python")} for s in shapes]
                    costs = [{plan:r["cycles"] for plan,r in t.items()} for t in tables]
                    path = optimal_plans_fast(costs,1)
                    fixed_path = [min((x for x in t if x.startswith("combined/")), key=t.get) for t in costs]
                    for policy,selected in (("fixed",fixed_path),("adaptive",path)):
                        cycles,changes = execution_cost(selected,costs,1)
                        counts = {k:sum(t[plan][k] for t,plan in zip(tables,selected))
                                  for k in ("load","hidden_load","stalls","drain","source_words","result_words","jobs")}
                        rows.append(dict(workload=name,P=p,W=w,multicast=mc,variant=variant,policy=policy,
                                         cycles=cycles,changes=changes,**counts))
                # Accumulator service sensitivity, same capacity for fixed/adaptive.
                for rate,latency in ((16,0),(4,1),(1,4)):
                    opt = Options(p,w,mc,True,True,rate,latency,True)
                    costs = [{f"{mode}/{mp}": estimate(s,mode,mp,opt)["cycles"] for mode in GEOMETRIES
                              for mp in ("balanced","python")} for s in shapes]
                    path=optimal_plans_fast(costs,1)
                    fixed=sum(min(v for k,v in t.items() if k.startswith("combined/")) for t in costs)
                    cycles=execution_cost(path,costs,1)[0]
                    sensitivity.append(dict(workload=name,P=p,W=w,multicast=mc,accumulator_rate=rate,
                                            accumulator_latency=latency,fixed=fixed,adaptive=cycles,speedup=fixed/cycles))
    write_csv(output/"hardware.csv",rows)
    write_csv(output/"accumulator_sensitivity.csv",sensitivity)
    return dict(rows=len(rows),sensitivity_rows=len(sensitivity),workloads=len(workloads),
                budgets=dict(PEs=64,A_int8_words=128,B_int8_words=128,output_int32_words=256),
                variants=variants,random_seed=382)


def timed(call, repeats=21):
    values=[]
    for _ in range(repeats):
        start=perf_counter_ns()
        result=call()
        values.append((perf_counter_ns()-start)/1e6)
    return result,median(values),sorted(values)[ceil(.95*len(values))-1]


def interleaved(calls,repeats=31):
    """Shuffle policies within each timing round to reduce host drift bias."""
    rng=Random(382)
    samples={key:[] for key in calls}
    results={}
    keys=list(calls)
    for iteration in range(repeats+3):
        rng.shuffle(keys)
        for key in keys:
            start=perf_counter_ns()
            results[key]=calls[key]()
            elapsed=(perf_counter_ns()-start)/1e6
            if iteration>=3:samples[key].append(elapsed)
    return {key:(results[key],median(values),sorted(values)[ceil(.95*len(values))-1])
            for key,values in samples.items()},samples


def planning_experiments(output):
    model=CyclePredictor(**json.loads((output/"inputs/predictor.json").read_text()))
    fabric=Fabric(FabricConfig(io_words_per_cycle=128))
    workloads=dict(vgg16=tuple(vgg16_layers()),prefill=tuple(decoder_layers(256)),decode=tuple(decoder_layers(1)))
    rows,profile_rows,timing_rows,sample_rows=[],[],[],[]
    for name,layers in workloads.items():
        shapes=tuple(layer.shape for layer in layers)
        unique=tuple(dict.fromkeys(shapes))
        h=lambda s:{p:heuristic_score(s,p,128) for p in fabric.plans(s)}
        n=lambda s:{p:model.predict(s,p,128) for p in fabric.plans(s)}
        print(f"Cold register-model profiling: {name}",flush=True)
        measured_wave.cache_clear()
        start=perf_counter()
        actual={s:{p:fabric.run(s,p)["summary"]["cycles"] for p in fabric.plans(s)} for s in unique}
        profile_ms=(perf_counter()-start)*1000
        for s,table in actual.items():
            profile_rows.extend(dict(workload=name,**asdict(s),plan=p,cycles=c) for p,c in table.items())
        def compile_with(fn,quick=False):
            # Charge request-signature preparation equally to all cold policies.
            request=PreparedRequest(shapes)
            table={s:fn(s) for s in request.unique}
            return quick_path(shapes,table) if quick else optimal_plans_fast([table[s] for s in shapes],16)
        # Independent timing calibration, followed by fresh evaluation samples.
        _,nn_budget,_=timed(lambda:compile_with(n),7)
        calls={policy:(lambda fn=fn,policy=policy:compile_with(fn,policy=="heuristic"))
               for policy,fn in (("heuristic",h),("neural",n),("exact",actual.__getitem__))}
        for clock in (100,1000):
            for uses in (1,10,100,10000,100000):
                def make_planner(clock=clock):
                    return BudgetPlanner(h,n,lambda _:actual,neural_ms=nn_budget,profile_ms=60000,clock_mhz=clock)
                calls[f"budget_{clock}_{uses}"]=(lambda make=make_planner,uses=uses:make().plan(shapes,expected_uses=uses))
                planner=make_planner()
                prepared=PreparedRequest(shapes)
                planner.plan(prepared,expected_uses=uses)
                calls[f"cache_{clock}_{uses}"]=(lambda planner=planner,prepared=prepared,uses=uses:
                                               planner.plan(prepared,expected_uses=uses))
                if clock==1000 and uses==1:
                    calls['cache_raw_signature']=(lambda planner=planner:planner.plan(shapes,expected_uses=1))
        observations,samples=interleaved(calls)
        for case,values in samples.items():
            sample_rows.extend(dict(workload=name,case=case,sample=i,ms=value) for i,value in enumerate(values))
        paths={policy:observations[policy][0] for policy in ('heuristic','neural','exact')}
        latency={policy:observations[policy][1] for policy in paths}
        for policy in (*paths,'cache_raw_signature','cache_1000_1'):
            _,ms,p95=observations[policy]
            timing_rows.append(dict(workload=name,policy=policy,median_ms=ms,p95_ms=p95,
                                    profile_ms=profile_ms if policy=="exact" else 0))
        actual_list=[actual[s] for s in shapes]
        fixed=sum(actual[s]["combined"] for s in shapes)
        oracle=execution_cost(paths["exact"],actual_list,16)[0]
        for clock in (100,1000):
            for uses in (1,10,100,10000,100000):
                (bp,decision,profiled),cold,p95=observations[f"budget_{clock}_{uses}"]
                _,warm,_=observations[f"cache_{clock}_{uses}"]
                # Identical cache lookup measurement for every compiled policy.
                # Fixed is credited with zero planning cost.
                for policy,path,setup,hit in (
                    ("fixed",("combined",)*len(shapes),0,0),
                    ("heuristic",paths["heuristic"],latency["heuristic"],warm),
                    ("neural",paths["neural"],latency["neural"],warm),
                    ("exact_cold",paths["exact"],profile_ms+latency["exact"],warm),
                    ("exact_precompiled",paths["exact"],0,warm),
                    ("budgeted",bp,cold+(profile_ms if profiled else 0),warm)):
                    cycles=execution_cost(path,actual_list,16)[0]
                    execution=cycles/(clock*1000)
                    total=setup+(uses-1)*hit+uses*execution
                    if policy=="exact_precompiled":
                        total+=hit  # first lookup also charged, offline profile separate
                    saved_per_use=(fixed-cycles)/(clock*1000)-hit
                    breakeven=max(1,ceil((setup-hit)/saved_per_use)) if saved_per_use>0 else None
                    rows.append(dict(workload=name,clock_mhz=clock,uses=uses,policy=policy,
                                     decision=decision if policy=="budgeted" else policy,cycles=cycles,
                                     oracle_cycles=oracle,fixed_cycles=fixed,setup_ms=setup,cache_ms=hit,
                                     profile_ms=profile_ms if policy in ("exact_cold","exact_precompiled") or profiled and policy=="budgeted" else 0,
                                     total_ms=total,fixed_total_ms=uses*fixed/(clock*1000),
                                     speedup=(uses*fixed/(clock*1000))/total,break_even_uses=breakeven))
    write_csv(output/"planning.csv",rows)
    write_csv(output/"planning_latency.csv",timing_rows)
    write_csv(output/"planning_samples.csv",sample_rows)
    write_csv(output/"planning_profiles.csv",profile_rows)
    return dict(rows=len(rows),profile_rows=len(profile_rows),timing_repeats=31,timing_warmup=3,timing_order_seed=382,
                clock_note="Assumed MHz; host CPU timing plus modeled GEMM execution, not device latency",
                profile_note="One fresh cold profiling run per workload; its measured cost is replayed for each policy scenario",
                gate_profile_budget_ms=60000,gate_uncertainty=.05)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=ROOT/"results_next_steps")
    parser.add_argument("--skip-planning",action="store_true")
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    started=perf_counter()
    inputs=snapshot(args.output)
    print("Checking independent estimator against saved RTL",flush=True)
    validation=timing_validation(args.output)
    print(validation,flush=True)
    print("Testing matched accumulation and prefetch designs",flush=True)
    hardware=hardware_experiments(args.output)
    planning=None if args.skip_planning else planning_experiments(args.output)
    sources=("scripts/benchmarks/benchmark_next_steps.py","systolic/rtl_cost.py","systolic/budget_planner.py",
             "systolic/model.py","systolic/fabric.py","systolic/fast_scheduler.py",
             "systolic/learned_cost.py","scripts/benchmarks/benchmark_generalization.py","scripts/benchmarks/benchmark_learned.py")
    manifest=dict(inputs=inputs,validation=validation,hardware=hardware,planning=planning,
                  runtime_seconds=perf_counter()-started,
                  sources={s:sha256((ROOT/s).read_text(encoding="utf-8").encode()).hexdigest() for s in sources})
    (args.output/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    print(f"Completed in {manifest['runtime_seconds']:.1f}s",flush=True)


if __name__=="__main__":
    main()
