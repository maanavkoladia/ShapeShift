"""Train on earlier GEMMs and evaluate a learned mapper on held-out ResNet-50."""
import argparse
import csv
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import fmean
from time import perf_counter

from scripts import REPO_ROOT
from scripts.benchmarks.benchmark_cnn import BATCHES, IO_RATES, SWITCH_COSTS
from scripts.benchmarks.benchmark_scheduler import write_csv
from systolic import Gemm
from systolic.cnn import resnet50_layers
from systolic.fabric import Fabric, FabricConfig, measured_wave
from systolic.learned_cost import CyclePredictor
from systolic.mapper import ModeMapper
from systolic.scheduler import geometry, optimal_plans


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as source:
        return list(csv.DictReader(source))


def dimensions(row):
    return Gemm(int(row["m"]), int(row["k"]), int(row["n"]))


def training_data(root, excluded_shapes):
    rates = {"io128": 128, "io32": 32}
    measurements = {}
    paths = (root / "results/fabric/all_plans.csv", root / "results/scheduler/profiles.csv")
    for path in paths:
        for row in read_csv(path):
            # The earlier fabric sweep charged a switch from combined on each split.
            scenario = row.get("io_scenario", row.get("scenario"))
            shape = dimensions(row)
            if scenario not in rates or shape in excluded_shapes:
                continue
            key = (shape, row["plan"], rates[scenario])
            cycles = int(row["cycles"]) - int(row.get("switch_cycles", 0))
            if measurements.setdefault(key, cycles) != cycles:
                raise ValueError(f"Conflicting training measurements for {key}")
    return [(*key, cycles) for key, cycles in measurements.items()], paths


def costs_by_shape(samples, bandwidth):
    grouped = {}
    for shape, plan, rate, cycles in samples:
        if rate == bandwidth:
            grouped.setdefault(shape, {})[plan] = cycles
    return grouped


def execution_cost(path, actual, switch):
    """Score every selected plan with measured cycles, including geometry transitions."""
    current = "combined"
    cycles = changes = 0
    for plan, options in zip(path, actual, strict=True):
        changes += geometry(plan) != current
        cycles += options[plan]
        current = geometry(plan)
    return cycles + changes * switch, changes


def shortlist(predicted, top=2):
    ranked = sorted(predicted, key=predicted.__getitem__)
    selected = set(ranked[:top]) | {"combined"}
    return tuple(plan for plan in predicted if plan in selected)


def profile_shortlist(workloads, model, profiled):
    """Time a cold-cache shortlist pass and verify each measured cost against the oracle."""
    layers = workloads[1]
    bandwidth = 128
    measured_wave.cache_clear()
    fabric = Fabric(FabricConfig(io_words_per_cycle=bandwidth))
    started = perf_counter()
    costs = {}
    for shape in dict.fromkeys(layer.shape for layer in layers):
        prediction = {plan: model.predict(shape, plan, bandwidth) for plan in fabric.plans(shape)}
        costs[shape] = {plan: fabric.run(shape, plan)["summary"]["cycles"]
                        for plan in shortlist(prediction)}
        if any(cycles != profiled[shape][plan] for plan, cycles in costs[shape].items()):
            raise RuntimeError(f"Shortlist profile diverged from the oracle for {shape}")
    profile_seconds = perf_counter() - started
    path = optimal_plans([costs[layer.shape] for layer in layers], 16)
    return dict(bandwidth=bandwidth, batch=1, profile_seconds=round(profile_seconds, 4),
                profiling_and_scheduling_seconds=round(perf_counter() - started, 4),
                measured_plans=sum(len(options) for options in costs.values()), steps=len(path))


def benchmark(cnn_output, output):
    root = REPO_ROOT
    workloads = {batch: tuple(resnet50_layers(batch)) for batch in BATCHES}
    excluded_shapes = {layer.shape for layers in workloads.values() for layer in layers}
    training, source_paths = training_data(root, excluded_shapes)
    if {shape for shape, _, _, _ in training} & excluded_shapes:
        raise RuntimeError("CNN workload leaked into training")
    started = perf_counter()
    model = CyclePredictor.fit(training)
    training_seconds = perf_counter() - started
    print(f"Trained on {len(training)} measured plans in {training_seconds:.2f} seconds", flush=True)
    cnn_profiles = cnn_output / "cnn_profiles.csv"
    measured = [(dimensions(row), row["plan"], int(row["bandwidth"]), int(row["cycles"]))
                for row in read_csv(cnn_profiles)]
    results, accuracy = [], []
    for bandwidth in IO_RATES:
        costs = costs_by_shape(measured, bandwidth)
        mapper = ModeMapper(FabricConfig(io_words_per_cycle=bandwidth),
                            costs_by_shape(training, bandwidth).items())
        for batch, layers in workloads.items():
            shapes = tuple(dict.fromkeys(layer.shape for layer in layers))
            predictions = {shape: {plan: model.predict(shape, plan, bandwidth)
                                   for plan in costs[shape]} for shape in shapes}
            narrowed = {shape: {plan: costs[shape][plan] for plan in shortlist(predictions[shape])}
                        for shape in shapes}
            actual = [costs[layer.shape] for layer in layers]
            predicted = [predictions[layer.shape] for layer in layers]
            candidates = [narrowed[layer.shape] for layer in layers]
            total_profiles = sum(len(options) for shape, options in costs.items() if shape in predictions)
            shortlist_profiles = sum(len(options) for options in narrowed.values())
            errors = [abs(predictions[shape][plan] / cycles - 1)
                      for shape in shapes for plan, cycles in costs[shape].items()]
            accuracy.append(dict(bandwidth=bandwidth, batch=batch, distinct_shapes=len(shapes),
                                 mean_absolute_relative_cost_error=fmean(errors),
                                 shortlist_has_fastest_plan=sum(
                                     min(narrowed[shape].values()) == min(costs[shape].values())
                                     for shape in shapes)))
            nearest = tuple(mapper.select(layer.shape, costs[layer.shape]) for layer in layers)
            for switch in SWITCH_COSTS:
                paths = {
                    "exact": (optimal_plans(actual, switch), total_profiles),
                    "nearest_neighbor": (nearest, 0),
                    "mlp_only": (optimal_plans(predicted, switch), 0),
                    "mlp_shortlist": (optimal_plans(candidates, switch), shortlist_profiles),
                }
                optimum = execution_cost(paths["exact"][0], actual, switch)[0]
                fixed = execution_cost(("combined",) * len(layers), actual, switch)[0]
                for policy, (path, count) in paths.items():
                    cycles, changes = execution_cost(path, actual, switch)
                    if cycles < optimum:
                        raise RuntimeError("Measured schedule beat the exact optimum")
                    results.append(dict(bandwidth=bandwidth, batch=batch, switch_cost=switch,
                                        policy=policy, cycles=cycles, mode_changes=changes,
                                        speedup_vs_fixed=fixed / cycles, excess_vs_exact=cycles / optimum - 1,
                                        full_profiles=total_profiles, required_profiles=count))
    print("Timing the shortlisted profiles from a cold wave cache", flush=True)
    timing = profile_shortlist(workloads, model, costs_by_shape(measured, 128))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "learned_comparison.csv", results)
    write_csv(output / "learned_accuracy.csv", accuracy)
    (output / "cycle_predictor.json").write_text(json.dumps(asdict(model), indent=2) + "\n",
                                                encoding="utf-8")
    manifest = dict(training_plans=len(training), training_shapes=len({shape for shape, _, _, _ in training}),
                    held_out_shapes=len(excluded_shapes), training_seconds=round(training_seconds, 4),
                    training_epochs=90, hidden_width=16, seed=42, comparisons=len(results),
                    shortlist_timing=timing,
                    source_sha256_normalized_lf={name: sha256((root / name).read_text(
                        encoding="utf-8").encode()).hexdigest()
                        for name in ("scripts/benchmarks/benchmark_learned.py", "systolic/learned_cost.py",
                                     "systolic/scheduler.py", "systolic/mapper.py")},
                    input_sha256={str(path.relative_to(root)) if path.is_relative_to(root) else str(path):
                                  sha256(path.read_bytes()).hexdigest()
                                  for path in (*source_paths, cnn_profiles.resolve())})
    (output / "learned_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(results)} learned-mapping comparisons", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cnn-output", type=Path, default=Path("results/cnn_mapping"))
    parser.add_argument("--output", type=Path, default=Path("results/cnn_mapping"))
    args = parser.parse_args()
    benchmark(args.cnn_output, args.output)


if __name__ == "__main__":
    main()
