"""Compare fixed and scheduled fabrics across matched memory configurations."""
import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

from scripts import REPO_ROOT
from scripts.benchmarks.benchmark_generalization import decoder_layers, vgg16_layers
from scripts.benchmarks.benchmark_learned import execution_cost
from scripts.benchmarks.benchmark_scheduler import write_csv
from systolic.cnn import resnet50_layers
from systolic.fast_scheduler import optimal_plans_fast
from systolic.memory import MemoryConfig, MemoryFabric
from systolic.scheduler import greedy_plans


SCENARIOS = {
    "backing_limited": (32, 128),
    "onchip_limited": (128, 32),
    "wide": (128, 128),
}
POLICIES = {
    "cold": {},
    "reuse": {"reuse": True},
    "double_cold": {"double_buffer": True},
    "double_reuse": {"double_buffer": True, "reuse": True},
    "reuse_multicast": {"reuse": True, "multicast": True},
    "double_reuse_multicast": {"double_buffer": True, "reuse": True, "multicast": True},
}
SWITCH = 16
SUM_FIELDS = (
    "compute_cycles", "input_stall_cycles", "output_service_cycles", "hidden_input_cycles",
    "reduction_cycles", "backing_service_cycles", "onchip_service_cycles", "backing_a_words",
    "backing_b_words", "backing_output_words", "onchip_a_words", "onchip_b_words",
    "onchip_output_words", "core_a_words", "core_b_words", "useful_macs", "rounds", "wave_steps",
    "retained_weight_waves", "avoided_preload_core_cycles",
)


def profile(fabric, shape):
    results = {plan: fabric.run(shape, plan) for plan in fabric.plans(shape)}
    config = fabric.fabric_config
    for result in results.values():
        if (result["a_buffer_words"] > config.a_buffer_words
                or result["out_buffer_words"] > config.out_buffer_words
                or result["physical_pes"] != config.rows * config.cols
                or result["weight_staging_words"] != config.rows * config.cols
                or result["weight_cache_words"] != fabric.memory.weight_cache_words):
            raise RuntimeError("A plan exceeded the common resource budget")
    return results


def compare(workloads, scenario, policy, memory):
    fabric = MemoryFabric(memory)
    profiles = {}
    comparisons = []
    for name, layers in workloads.items():
        for layer in layers:
            if layer.shape not in profiles:
                profiles[layer.shape] = profile(fabric, layer.shape)
        costs = [{plan: result["cycles"] for plan, result in profiles[layer.shape].items()}
                 for layer in layers]
        paths = {
            "fixed": ("combined",) * len(layers),
            "always_split": ("split_four",) * len(layers),
            "greedy": greedy_plans(costs, SWITCH),
            "optimal": optimal_plans_fast(costs, SWITCH),
        }
        fixed, _ = execution_cost(paths["fixed"], costs, SWITCH)
        optimum, _ = execution_cost(paths["optimal"], costs, SWITCH)
        for schedule, path in paths.items():
            cycles, changes = execution_cost(path, costs, SWITCH)
            counts = {field: 0 for field in SUM_FIELDS}
            for layer, plan in zip(layers, path, strict=True):
                for key in counts:
                    counts[key] += profiles[layer.shape][plan][key]
            switch_cycles = changes * SWITCH
            accounted = sum(counts[key] for key in ("compute_cycles", "input_stall_cycles",
                                                     "output_service_cycles", "reduction_cycles"))
            if cycles < optimum or cycles != accounted + switch_cycles:
                raise RuntimeError("Schedule cost failed verification")
            comparisons.append(dict(scenario=scenario, policy=policy, workload=name, schedule=schedule,
                                     cycles=cycles, speedup_vs_matched_fixed=fixed / cycles,
                                     mode_changes=changes, switch_cycles=switch_cycles, **counts))
    data = [dict(scenario=scenario, policy=policy, **asdict(shape), plan=plan, **result)
            for shape, results in profiles.items() for plan, result in results.items()]
    return comparisons, data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results_memory"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    workloads = dict(resnet50=tuple(resnet50_layers(1)), vgg16=tuple(vgg16_layers()),
                     decoder_prefill=tuple(decoder_layers(256)), decoder_decode=tuple(decoder_layers(1)))
    comparisons, profiles, configs = [], [], {}
    for scenario, (backing, onchip) in SCENARIOS.items():
        configs[scenario] = {}
        for policy, options in POLICIES.items():
            print(f"{scenario}: {policy}", flush=True)
            memory = MemoryConfig(backing, onchip, **options)
            configs[scenario][policy] = asdict(memory)
            rows, measured = compare(workloads, scenario, policy, memory)
            comparisons.extend(rows)
            profiles.extend(measured)
    write_csv(args.output / "comparison.csv", comparisons)
    write_csv(args.output / "profiles.csv", profiles)
    root = REPO_ROOT
    sources = ("scripts/benchmarks/benchmark_memory.py", "systolic/memory.py", "systolic/model.py",
               "systolic/fabric.py", "systolic/fast_scheduler.py", "scripts/benchmarks/benchmark_generalization.py",
               "systolic/cnn.py", "systolic/scheduler.py")
    manifest = dict(workloads={name: len(layers) for name, layers in workloads.items()},
                    switch_cycles=SWITCH, configs=configs,
                    budgets=dict(pes=16384, a_buffer_words=16384, out_buffer_words=16384,
                                 weight_staging_words=16384, weight_cache_words=16384),
                    runtime_seconds=round(perf_counter() - started, 2),
                    comparisons=len(comparisons), profiles=len(profiles),
                    source_sha256_normalized_lf={
                        name: sha256((root / name).read_text(encoding="utf-8").encode()).hexdigest()
                        for name in sources})
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(comparisons)} comparisons in {manifest['runtime_seconds']} seconds", flush=True)


if __name__ == "__main__":
    main()
