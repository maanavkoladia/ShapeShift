"""Benchmark the complete ResNet-50 v1.5 GEMM trace at batch one and eight."""
import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

from scripts import REPO_ROOT
from scripts.benchmarks.benchmark_scheduler import write_csv
from systolic.cnn import resnet50_layers
from systolic.fabric import Fabric, FabricConfig
from systolic.scheduler import POLICIES, SequenceScheduler


IO_RATES = (128, 32)
BATCHES = (1, 8)
SWITCH_COSTS = (0, 16, 128, 512, 2048)


def benchmark(output):
    output.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    traces, comparisons, profiles, profiling = [], [], [], []
    workloads = {batch: tuple(resnet50_layers(batch)) for batch in BATCHES}
    for bandwidth in IO_RATES:
        scheduler = SequenceScheduler(Fabric(FabricConfig(io_words_per_cycle=bandwidth)))
        for batch, layers in workloads.items():
            print(f"Profiling ResNet-50 batch {batch} at I/O {bandwidth}", flush=True)
            profile_started = perf_counter()
            old_count = len(profiles)
            for layer in layers:
                if layer.shape in scheduler.profiles:
                    continue
                for plan, cycles in scheduler.profile(layer.shape).items():
                    profiles.append(dict(bandwidth=bandwidth, **asdict(layer.shape),
                                         plan=plan, cycles=cycles))
            profiling.append(dict(bandwidth=bandwidth, batch=batch, plans=len(profiles) - old_count,
                                  seconds=round(perf_counter() - profile_started, 4)))
            for switch in SWITCH_COSTS:
                schedules = {policy: scheduler.schedule(layers, policy, switch_cycles=switch)
                             for policy in POLICIES}
                fixed = schedules["fixed"]["cycles"]
                optimal = schedules["optimal"]["cycles"]
                for policy, schedule in schedules.items():
                    if schedule["cycles"] < optimal:
                        raise RuntimeError("Optimal schedule lost to a baseline")
                    comparisons.append(dict(bandwidth=bandwidth, batch=batch, switch_cost=switch,
                                            **{key: value for key, value in schedule.items() if key != "steps"},
                                            speedup_vs_fixed=fixed / schedule["cycles"]))
                    if switch == 16:
                        for index, step in enumerate(schedule["steps"], start=1):
                            traces.append(dict(bandwidth=bandwidth, batch=batch, policy=policy, index=index,
                                               **step["shape"], **{key: value for key, value in step.items()
                                                                   if key != "shape"}))
    write_csv(output / "cnn_comparison.csv", comparisons)
    write_csv(output / "cnn_profiles.csv", profiles)
    write_csv(output / "cnn_schedules.csv", traces)
    manifest = dict(model="ResNet-50 v1.5", input_size=224, batches=BATCHES,
                    io_words_per_cycle=IO_RATES, switch_costs=SWITCH_COSTS,
                    default_fabric=asdict(FabricConfig()), layers=len(workloads[1]),
                    distinct_shapes={batch: len({layer.shape for layer in layers})
                                     for batch, layers in workloads.items()},
                    profiles=len(profiles), comparisons=len(comparisons), traces=len(traces),
                    profiling=profiling,
                    runtime_seconds=round(perf_counter() - started, 2),
                    source_sha256={name: sha256((REPO_ROOT / name).read_text(
                        encoding="utf-8").encode()).hexdigest()
                        for name in ("scripts/benchmarks/benchmark_cnn.py", "systolic/cnn.py", "systolic/model.py",
                                     "systolic/fabric.py", "systolic/scheduler.py")})
    (output / "cnn_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(profiles)} profiles and {len(comparisons)} comparisons in "
          f"{manifest['runtime_seconds']} seconds", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results_cnn_mapping"))
    benchmark(parser.parse_args().output)


if __name__ == "__main__":
    main()
