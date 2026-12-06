"""Benchmark sequence scheduling on illustrative decoder prefill and decode."""
import argparse
import csv
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

from scripts import REPO_ROOT
from systolic.fabric import Fabric, FabricConfig
from systolic.scheduler import POLICIES, SequenceScheduler, transformer_layers


IO_RATES = {"ideal": None, "io128": 128, "io32": 32}
SWITCH_CYCLES = (0, 16, 128, 512, 2048)
MODEL = dict(blocks=12, hidden=768, heads=12, feed_forward=3072, context=128)


def benchmark():
    workloads = {phase: tuple(transformer_layers(tokens, **MODEL))
                 for phase, tokens in (("prefill", MODEL["context"]), ("decode", 1))}
    comparisons, reference_steps, profiles = [], [], []
    for name, rate in IO_RATES.items():
        print(f"Profiling {name}", flush=True)
        scheduler = SequenceScheduler(Fabric(FabricConfig(io_words_per_cycle=rate)))
        for phase, layers in workloads.items():
            for cost in SWITCH_CYCLES:
                schedules = {policy: scheduler.schedule(layers, policy, switch_cycles=cost)
                             for policy in POLICIES}
                fixed = schedules["fixed"]["cycles"]
                greedy = schedules["greedy"]["cycles"]
                best = schedules["optimal"]["cycles"]
                if any(result["cycles"] < best for result in schedules.values()):
                    raise RuntimeError(f"Optimal schedule lost on {name}/{phase}/{cost}")
                for policy, schedule in schedules.items():
                    row = {key: value for key, value in schedule.items() if key != "steps"}
                    comparisons.append(dict(io_scenario=name, phase=phase,
                                            switch_cost=cost, **row,
                                            speedup_vs_fixed=fixed / row["cycles"],
                                            greedy_excess_cycles=greedy - best))
                    if name == "io128" and cost == 16:
                        for index, step in enumerate(schedule["steps"], start=1):
                            row = {key: value for key, value in step.items() if key != "shape"}
                            reference_steps.append(dict(phase=phase, policy=policy, index=index,
                                                        **step["shape"], **row))
        for shape, options in scheduler.profiles.items():
            for plan, cycles in options.items():
                profiles.append(dict(io_scenario=name, **asdict(shape), plan=plan, cycles=cycles))
    return comparisons, reference_steps, profiles


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/scheduler"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    comparisons, reference_steps, profiles = benchmark()
    write_csv(args.output / "comparison.csv", comparisons)
    write_csv(args.output / "reference_schedules.csv", reference_steps)
    write_csv(args.output / "profiles.csv", profiles)
    root = REPO_ROOT
    sources = ("systolic/model.py", "systolic/fabric.py", "systolic/scheduler.py",
               "scripts/benchmarks/benchmark_scheduler.py")
    manifest = dict(model=MODEL, fabric=asdict(FabricConfig()), io_rates=IO_RATES,
                    switch_cycles=SWITCH_CYCLES, comparisons=len(comparisons),
                    reference_steps=len(reference_steps), profiles=len(profiles),
                    runtime_seconds=round(perf_counter() - started, 2),
                    source_sha256_normalized_lf={
                        name: sha256((root / name).read_text(encoding="utf-8").encode()).hexdigest()
                        for name in sources})
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(comparisons)} comparisons and {len(profiles)} plan profiles "
          f"to {args.output} in {manifest['runtime_seconds']} seconds")


if __name__ == "__main__":
    main()
