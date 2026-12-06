"""Test a frozen MLP and a budget-matched heuristic on new model traces."""
import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

from scripts import REPO_ROOT
from scripts.benchmarks.benchmark_cnn import IO_RATES, SWITCH_COSTS
from scripts.benchmarks.benchmark_learned import execution_cost, shortlist, training_data
from scripts.benchmarks.benchmark_scheduler import write_csv
from systolic import Gemm
from systolic.cnn import resnet50_layers
from systolic.fabric import Fabric, FabricConfig, ceildiv, measured_wave
from systolic.learned_cost import CyclePredictor, GEOMETRIES
from systolic.scheduler import Layer, SequenceScheduler, geometry, optimal_plans, transformer_layers


def vgg16_layers():
    """VGG-16 configuration D with 224×224 RGB input and batch one."""
    side = 224
    inputs = 3
    for stage, (outputs, repeats) in enumerate(((64, 2), (128, 2), (256, 3),
                                                 (512, 3), (512, 3)), start=1):
        for index in range(1, repeats + 1):
            yield Layer(f"stage{stage}.conv{index}", Gemm(side * side, 9 * inputs, outputs))
            inputs = outputs
        side //= 2
    yield Layer("classifier.fc1", Gemm(1, side * side * inputs, 4096))
    yield Layer("classifier.fc2", Gemm(1, 4096, 4096))
    yield Layer("classifier.fc3", Gemm(1, 4096, 1000))


def decoder_layers(tokens):
    return transformer_layers(tokens, 256, blocks=12, hidden=1024, heads=16, feed_forward=4096)


def heuristic_score(shape, plan, bandwidth):
    """Rank candidate plans using padded tiles and transfer volume, without profiling."""
    rows, cols, cores, wave = GEOMETRIES[geometry(plan)]
    shards = int(plan.split("/k")[1]) if "/k" in plan else 1
    m_tiles = ceildiv(shape.m, wave)
    n_tiles = ceildiv(shape.n, cols)
    k_tiles = ceildiv(shape.k, shards * rows)
    widest_m = min(shape.m, wave)
    widest_n = min(shape.n, cols)
    jobs = ceildiv(m_tiles * n_tiles, cores // shards)
    compute = jobs * k_tiles * (widest_m + 2 * rows + widest_n - 2)
    words = shape.m * shape.k * n_tiles + shape.k * shape.n * m_tiles + shape.m * shape.n
    adds = shape.m * shape.n * (shards - 1)
    return compute + words / bandwidth + adds / 128


def candidates(shape, plans, model, bandwidth):
    predicted = {plan: model.predict(shape, plan, bandwidth) for plan in plans}
    learned = shortlist(predicted)
    ranked = sorted((plan for plan in plans if plan != "combined"),
                    key=lambda plan: heuristic_score(shape, plan, bandwidth))
    selected = set(ranked[:len(learned) - 1]) | {"combined"}
    heuristic = tuple(plan for plan in plans if plan in selected)
    if len(heuristic) != len(learned):
        raise RuntimeError("Shortlists do not have matching profile budgets")
    return predicted, learned, heuristic


def timed_profiles(layers, candidate_plans, bandwidth):
    """Profile selected plans from an empty PE-wave cache."""
    measured_wave.cache_clear()
    fabric = Fabric(FabricConfig(io_words_per_cycle=bandwidth))
    started = perf_counter()
    measured = {shape: {plan: fabric.run(shape, plan)["summary"]["cycles"] for plan in plans}
                for shape, plans in candidate_plans.items()}
    optimal_plans([measured[layer.shape] for layer in layers], 16)
    return measured, perf_counter() - started


def benchmark(model_file, output):
    root = REPO_ROOT
    frozen_bytes = model_file.read_bytes()
    model = CyclePredictor(**json.loads(frozen_bytes))
    workloads = {
        "vgg16": tuple(vgg16_layers()),
        "decoder_prefill": tuple(decoder_layers(256)),
        "decoder_decode": tuple(decoder_layers(1)),
    }
    excluded = {layer.shape for batch in (1, 8) for layer in resnet50_layers(batch)}
    training, _ = training_data(root, excluded)
    trained_shapes = {shape for shape, _, _, _ in training}
    overlap = {name: sorted((asdict(shape) for shape in {layer.shape for layer in layers}
                             & trained_shapes), key=lambda dims: tuple(dims.values()))
               for name, layers in workloads.items()}
    comparisons, timings, profiles = [], [], []
    for name, layers in workloads.items():
        print(f"Profiling {name}", flush=True)
        shapes = tuple(dict.fromkeys(layer.shape for layer in layers))
        for bandwidth in IO_RATES:
            scheduler = SequenceScheduler(Fabric(FabricConfig(io_words_per_cycle=bandwidth)))
            predicted, learned, heuristic = {}, {}, {}
            for shape in shapes:
                predicted[shape], learned[shape], heuristic[shape] = candidates(
                    shape, scheduler.fabric.plans(shape), model, bandwidth)
            all_candidates = {shape: scheduler.fabric.plans(shape) for shape in shapes}
            plan_sets = {"exact": all_candidates, "mlp_shortlist": learned,
                         "heuristic_shortlist": heuristic}
            if bandwidth == 128:
                measured = {}
                for policy, plan_set in plan_sets.items():
                    print(f"  Timing {policy} from a cold cache", flush=True)
                    measured[policy], seconds = timed_profiles(layers, plan_set, bandwidth)
                    timings.append(dict(workload=name, bandwidth=bandwidth, policy=policy,
                                        profiles=sum(map(len, plan_set.values())), seconds=round(seconds, 4)))
                actual = measured["exact"]
                if any(cycles != actual[shape][plan]
                       for table in measured.values() for shape, entries in table.items()
                       for plan, cycles in entries.items()):
                    raise RuntimeError(f"Cold profile disagrees with exhaustive profile for {name}")
            else:
                actual = {shape: scheduler.profile(shape) for shape in shapes}
            for shape, entries in actual.items():
                for plan, cycles in entries.items():
                    profiles.append(dict(workload=name, bandwidth=bandwidth, **asdict(shape),
                                         plan=plan, cycles=cycles,
                                         mlp_shortlisted=plan in learned[shape],
                                         heuristic_shortlisted=plan in heuristic[shape]))
            profile_counts = {policy: sum(map(len, plan_set.values()))
                              for policy, plan_set in plan_sets.items()}
            full_costs = [actual[layer.shape] for layer in layers]
            tables = {policy: [{plan: actual[layer.shape][plan] for plan in plan_set[layer.shape]}
                               for layer in layers] for policy, plan_set in plan_sets.items()}
            tables["mlp_only"] = [predicted[layer.shape] for layer in layers]
            for switch in SWITCH_COSTS:
                paths = {policy: optimal_plans(costs, switch) for policy, costs in tables.items()}
                paths["fixed"] = ("combined",) * len(layers)
                paths["always_split"] = ("split_four",) * len(layers)
                scores = {policy: execution_cost(path, full_costs, switch) for policy, path in paths.items()}
                exact = scores["exact"][0]
                fixed = scores["fixed"][0]
                for policy, (cycles, changes) in scores.items():
                    if cycles < exact:
                        raise RuntimeError(f"A schedule beat the measured optimum for {name}")
                    comparisons.append(dict(workload=name, bandwidth=bandwidth, switch_cost=switch,
                                            policy=policy, layers=len(layers), cycles=cycles,
                                            changes=changes, excess_vs_exact=cycles / exact - 1,
                                            speedup_vs_fixed=fixed / cycles,
                                            profiles=profile_counts.get(policy, 0)))

    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "comparison.csv", comparisons)
    write_csv(output / "timings.csv", timings)
    write_csv(output / "profiles.csv", profiles)
    if model_file.read_bytes() != frozen_bytes:
        raise RuntimeError("The frozen model changed during evaluation")
    manifest = dict(model_sha256=sha256(frozen_bytes).hexdigest(), training_shape_count=len(trained_shapes),
                    training_shape_overlaps=overlap, workload_layers={name: len(layers) for name, layers
                                                                      in workloads.items()},
                    decoder=dict(blocks=12, hidden=1024, heads=16, context=256, feed_forward=4096),
                    bandwidths=IO_RATES, switch_costs=SWITCH_COSTS, timing_switch_cycles=16,
                    rows=dict(comparison=len(comparisons), timings=len(timings), profiles=len(profiles)),
                    source_sha256_normalized_lf={name: sha256((root / name).read_text(
                        encoding="utf-8").encode()).hexdigest()
                        for name in ("scripts/benchmarks/benchmark_generalization.py", "scripts/benchmarks/benchmark_learned.py",
                                     "systolic/learned_cost.py", "systolic/model.py",
                                     "systolic/fabric.py", "systolic/scheduler.py")})
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(comparisons)} comparisons and {len(timings)} cold-cache timings", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("results_cnn_mapping/cycle_predictor.json"))
    parser.add_argument("--output", type=Path, default=Path("results_generalization"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    benchmark(args.model, args.output)


if __name__ == "__main__":
    main()
