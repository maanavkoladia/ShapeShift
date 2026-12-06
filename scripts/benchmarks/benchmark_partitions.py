"""Compare finer PE partitions, wave lengths, and a larger fabric."""
import argparse
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from time import perf_counter, perf_counter_ns

from scripts import REPO_ROOT
from scripts.benchmarks.benchmark_generalization import decoder_layers, vgg16_layers
from scripts.benchmarks.benchmark_learned import execution_cost
from scripts.benchmarks.benchmark_memory import POLICIES, profile
from scripts.benchmarks.benchmark_replay import Request, request_layers
from scripts.benchmarks.benchmark_scheduler import write_csv
from systolic import Gemm
from systolic.fabric import FabricConfig
from systolic.fast_scheduler import optimal_plans_fast
from systolic.memory import MemoryConfig, MemoryFabric
from systolic.scheduler import Layer, geometry


MEMORY_CASES = {"backing_limited": (32, 128), "onchip_limited": (128, 32)}
MEMORY_POLICIES = ("reuse", "reuse_multicast", "double_reuse", "double_reuse_multicast")
SWITCHES = (16, 128)
MULTICAST_PENALTY = 16


def fine_workloads():
    return dict(vgg16=tuple(vgg16_layers()), decoder_prefill=tuple(decoder_layers(256)),
                mixed_decode=request_layers(Request("decode", (63, 257, 1023, 2049))))


def scale_workloads():
    return {name: (Layer(name, Gemm(*shape)),) for name, shape in {
        "aligned": (256, 256, 256),
        "short_stream": (8, 128, 512),
        "deep_narrow": (1, 1024, 64),
    }.items()}


def collect(size, grid, rates, workloads, divisors, policies):
    """Measure each shape once per offered memory and wave configuration."""
    config = FabricConfig(size, size, size * size, size * size)
    shapes = tuple(dict.fromkeys(layer.shape for layers in workloads.values() for layer in layers))
    library = {shape: {} for shape in shapes}
    for divisor in divisors:
        for policy in policies:
            print(f"  grid {grid}, wave divisor {divisor}, {policy}", flush=True)
            memory = MemoryConfig(*rates, weight_cache_words=size * size, **POLICIES[policy])
            fabric = MemoryFabric(memory, config, partition_grid=grid, wave_divisor=divisor)
            for shape in shapes:
                for plan, result in profile(fabric, shape).items():
                    library[shape][plan, policy, divisor] = result
    return library


def candidates(library, topology, divisors):
    """Select the cheapest local memory and wave setting for each legal plan."""
    costs, settings = {}, {}
    for shape, profiles in library.items():
        costs[shape], settings[shape] = {}, {}
        for (plan, policy, divisor), result in profiles.items():
            mode = geometry(plan)
            if divisor not in divisors or (topology == "fixed" and plan != "combined"):
                continue
            if topology == "legacy" and mode.startswith("grid_"):
                continue
            penalty = (MULTICAST_PENALTY * result["wave_steps"]
                       if policy.endswith("_multicast") and mode != "combined" else 0)
            cycles = result["cycles"] + penalty
            if plan not in costs[shape] or cycles < costs[shape][plan]:
                costs[shape][plan] = cycles
                settings[shape][plan] = (policy, divisor)
    return costs, settings


def count_string(counts):
    return " | ".join(f"{key}={count}" for key, count in sorted(counts.items()))


def compare(library, workloads, arm_specs, switches):
    cases = {name: candidates(library, topology, divisors)
             for name, (topology, divisors) in arm_specs.items()}
    for workload, layers in workloads.items():
        shapes = tuple(layer.shape for layer in layers)
        unique_shapes = tuple(dict.fromkeys(shapes))
        for switch in switches:
            benchmark = {}
            for arm, (costs, settings) in cases.items():
                tables = [costs[shape] for shape in shapes]
                path = optimal_plans_fast(tables, switch)
                benchmark[arm] = (tables, path, settings)
            observations = {arm: [] for arm in benchmark}
            for trial in range(10):
                items = list(benchmark) if trial % 2 == 0 else list(reversed(benchmark))
                for arm in items:
                    tables, _, _ = benchmark[arm]
                    start = perf_counter_ns()
                    optimal_plans_fast(tables, switch)
                    if trial:
                        observations[arm].append((perf_counter_ns() - start) / 1e6)
            fixed, _ = execution_cost(benchmark["fixed_max"][1], benchmark["fixed_max"][0], switch)
            for arm, (tables, path, settings) in benchmark.items():
                topology, divisors = arm_specs[arm]
                cycles, changes = execution_cost(path, tables, switch)
                modes = Counter(geometry(plan) for plan in path)
                wave_settings = Counter(settings[shape][plan][1]
                                        for shape, plan in zip(shapes, path, strict=True))
                allowed = sum(
                    divisor in divisors and (topology != "fixed" or plan == "combined")
                    and (topology != "legacy" or not geometry(plan).startswith("grid_"))
                    for shape in unique_shapes for plan, _, divisor in library[shape]
                )
                yield dict(workload=workload, arm=arm, switch_cycles=switch, cycles=cycles,
                           speedup_vs_fixed_max=fixed / cycles, mode_changes=changes,
                           planning_median_ms=round(median(observations[arm]), 5),
                           plan_profiles=allowed, mode_counts=count_string(modes),
                           wave_divisor_counts=count_string(wave_settings))


def raw_rows(library, label, size):
    for shape, options in library.items():
        for (plan, policy, divisor), profile_row in options.items():
            yield dict(study=label, size=size, **asdict(shape), plan=plan, memory_policy=policy,
                       wave_divisor=divisor, cycles=profile_row["cycles"],
                       wave_steps=profile_row["wave_steps"], wave_rows=profile_row["a_wave_rows"],
                       pes=profile_row["physical_pes"], a_buffer_words=profile_row["a_buffer_words"],
                       out_buffer_words=profile_row["out_buffer_words"],
                       weight_cache_words=profile_row["weight_cache_words"])


def run_fine(output):
    workloads = fine_workloads()
    comparisons, profiles, elapsed = [], [], {}
    for scenario, rates in MEMORY_CASES.items():
        print(f"128x128 finer partition study: {scenario}", flush=True)
        started = perf_counter()
        divisors = (1, 2) if scenario == "backing_limited" else (1,)
        library = collect(128, 4, rates, workloads, divisors, MEMORY_POLICIES)
        arms = {"fixed_max": ("fixed", (1,)), "legacy_max": ("legacy", (1,)),
                "fine_max": ("fine", (1,))}
        if len(divisors) > 1:
            arms.update(fixed_tuned=("fixed", divisors), legacy_tuned=("legacy", divisors),
                        fine_tuned=("fine", divisors))
        comparisons.extend(dict(scenario=scenario, **row)
                           for row in compare(library, workloads, arms, SWITCHES))
        profiles.extend(raw_rows(library, scenario, 128))
        elapsed[scenario] = round(perf_counter() - started, 4)
    write_csv(output / "fine_comparison.csv", comparisons)
    write_csv(output / "fine_profiles.csv", profiles)
    return dict(comparisons=len(comparisons), profiles=len(profiles), runtime_seconds=elapsed)


def run_scale(output):
    workloads = scale_workloads()
    comparisons, profiles, elapsed = [], [], {}
    for size in (128, 256):
        print(f"{size}x{size} scaling study", flush=True)
        started = perf_counter()
        library = collect(size, 2, MEMORY_CASES["backing_limited"], workloads, (1,),
                          ("reuse", "double_reuse_multicast"))
        arms = {"fixed_max": ("fixed", (1,)), "legacy_max": ("legacy", (1,))}
        comparisons.extend(dict(size=size, **row) for row in compare(library, workloads, arms, (16,)))
        profiles.extend(raw_rows(library, "scaling", size))
        elapsed[size] = round(perf_counter() - started, 4)
    write_csv(output / "scale_comparison.csv", comparisons)
    write_csv(output / "scale_profiles.csv", profiles)
    return dict(comparisons=len(comparisons), profiles=len(profiles), runtime_seconds=elapsed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/partitions"))
    parser.add_argument("--study", choices=("fine", "scale", "all"), default="all")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    studies = {"fine": run_fine, "scale": run_scale}
    root = REPO_ROOT
    sources = ("scripts/benchmarks/benchmark_partitions.py", "scripts/benchmarks/benchmark_memory.py", "scripts/benchmarks/benchmark_replay.py",
               "systolic/fabric.py", "systolic/memory.py", "systolic/model.py",
               "systolic/fast_scheduler.py")
    for name, run in studies.items():
        if args.study in (name, "all"):
            summary = run(args.output)
            summary.update(memory_cases=MEMORY_CASES, multicast_step_penalty=MULTICAST_PENALTY,
                           source_sha256_normalized_lf={
                               source: sha256((root / source).read_text(encoding="utf-8").encode()).hexdigest()
                               for source in sources})
            (args.output / f"{name}_manifest.json").write_text(
                json.dumps(summary, indent=2) + "\n", encoding="utf-8")
            print(f"Wrote {name} results", flush=True)


if __name__ == "__main__":
    main()
