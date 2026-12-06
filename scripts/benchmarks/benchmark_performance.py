"""Measure planning latency, decode schedule reuse, and modeled multicast."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from statistics import median
from time import perf_counter, perf_counter_ns

from scripts import REPO_ROOT
from scripts.benchmarks.benchmark_generalization import decoder_layers, vgg16_layers
from scripts.benchmarks.benchmark_learned import execution_cost
from scripts.benchmarks.benchmark_scheduler import write_csv
from systolic.cnn import resnet50_layers
from systolic.fabric import Fabric, FabricConfig, ceildiv
from systolic.fast_scheduler import PlanCache, optimal_plans_fast
from systolic.learned_cost import CyclePredictor
from systolic.scheduler import SequenceScheduler, optimal_plans, transformer_layers


SWITCH = 16


def prediction_function(model, fabric, bandwidth):
    def predict(shape):
        return {plan: model.predict(shape, plan, bandwidth) for plan in fabric.plans(shape)}
    return predict


def predicted_path(shapes, profile, solve):
    table = {shape: profile(shape) for shape in dict.fromkeys(shapes)}
    return solve([table[shape] for shape in shapes], SWITCH)


def latency_cases(workloads, model):
    scheduler = SequenceScheduler(Fabric(FabricConfig(io_words_per_cycle=128)))
    predicted = prediction_function(model, scheduler.fabric, 128)
    cache = PlanCache(predicted)
    cases, scores = {}, {}
    for name, layers in workloads.items():
        shapes = tuple(layer.shape for layer in layers)
        actual = [scheduler.profile(shape) for shape in shapes]
        original = predicted_path(shapes, predicted, optimal_plans)
        fast = predicted_path(shapes, predicted, optimal_plans_fast)
        cached = cache.plan(shapes, SWITCH)
        if fast != cached:
            raise RuntimeError("Cache changed the optimized path")
        expected = [predicted(shape) for shape in shapes]
        if execution_cost(original, expected, SWITCH) != execution_cost(fast, expected, SWITCH):
            raise RuntimeError("Fast and reference solvers differ on predicted objective")
        true_original = optimal_plans(actual, SWITCH)
        true_fast = optimal_plans_fast(actual, SWITCH)
        if execution_cost(true_original, actual, SWITCH) != execution_cost(true_fast, actual, SWITCH):
            raise RuntimeError("Fast and reference solvers differ on measured objective")
        scores[name] = {
            "reference": execution_cost(original, actual, SWITCH)[0],
            "fast": execution_cost(fast, actual, SWITCH)[0],
            "cached": execution_cost(cached, actual, SWITCH)[0],
            "fixed": execution_cost(("combined",) * len(shapes), actual, SWITCH)[0],
        }
        cases[name, "reference"] = lambda shapes=shapes: predicted_path(shapes, predicted, optimal_plans)
        cases[name, "fast"] = lambda shapes=shapes: predicted_path(shapes, predicted, optimal_plans_fast)
        cases[name, "cached"] = lambda shapes=shapes: cache.plan(shapes, SWITCH)
    return cases, scores


def benchmark_latency(workloads, model):
    cases, scores = latency_cases(workloads, model)
    samples = {key: [] for key in cases}
    ordered = list(cases)
    rng = Random(42)
    for iteration in range(66):
        rng.shuffle(ordered)
        for key in ordered:
            start = perf_counter_ns()
            cases[key]()
            elapsed = perf_counter_ns() - start
            if iteration >= 6:
                samples[key].append(elapsed / 1e6)
    for (name, policy), values in samples.items():
        yield dict(workload=name, policy=policy, median_ms=round(median(values), 5),
                   p95_ms=round(sorted(values)[56], 5), runs=len(values),
                   fixed_cycles=scores[name]["fixed"], measured_execution_cycles=scores[name][policy])


def benchmark_buckets(model):
    scheduler = SequenceScheduler(Fabric(FabricConfig(io_words_per_cycle=128)))
    predicted = prediction_function(model, scheduler.fabric, 128)
    cache = PlanCache(predicted)
    settings = dict(blocks=12, hidden=1024, heads=16, feed_forward=4096)
    contexts = (224, 232, 240, 248, 255, 256, 257, 264, 272, 280, 288)
    for context in contexts:
        actual_shapes = tuple(layer.shape for layer in transformer_layers(1, context, **settings))
        actual = [scheduler.profile(shape) for shape in actual_shapes]
        optimal, _ = execution_cost(optimal_plans_fast(actual, SWITCH), actual, SWITCH)
        fixed, _ = execution_cost(("combined",) * len(actual_shapes), actual, SWITCH)
        for width in (1, 16, 32, 64):
            rounded = ceildiv(context, width) * width
            bucket_shapes = tuple(layer.shape for layer in transformer_layers(1, rounded, **settings))
            planned = cache.plan(bucket_shapes, SWITCH)
            cycles, _ = execution_cost(planned, actual, SWITCH)
            yield dict(context=context, bucket_width=width, scheduled_context=rounded, cycles=cycles,
                       optimal_cycles=optimal, fixed_cycles=fixed, excess_vs_optimal=cycles / optimal - 1)


def benchmark_multicast(workloads):
    for bandwidth in (32, 128):
        fabric = Fabric(FabricConfig(io_words_per_cycle=bandwidth))
        default, shared = {}, {}
        for name, layers in workloads.items():
            for layer in layers:
                shape = layer.shape
                if shape in default:
                    continue
                default[shape], shared[shape] = {}, {}
                for plan in fabric.plans(shape):
                    base = fabric.run(shape, plan)["summary"]
                    multicast = fabric.run(shape, plan, multicast=True)["summary"]
                    if multicast["cycles"] > base["cycles"] or multicast["compute_cycles"] != base["compute_cycles"]:
                        raise RuntimeError("Multicast changed compute or increased cycles")
                    default[shape][plan] = base
                    shared[shape][plan] = multicast
            for delivery, profiles in (("unicast", default), ("multicast", shared)):
                costs = [{plan: result["cycles"] for plan, result in profiles[layer.shape].items()}
                         for layer in layers]
                path = optimal_plans_fast(costs, SWITCH)
                cycles, changes = execution_cost(path, costs, SWITCH)
                input_words = 0
                for layer, plan in zip(layers, path, strict=True):
                    result = profiles[layer.shape][plan]
                    input_words += (result["shared_input_words"] if delivery == "multicast"
                                    else result["activations_in"] + result["weights_in"])
                yield dict(workload=name, bandwidth=bandwidth, delivery=delivery, cycles=cycles,
                           mode_changes=changes, input_words=input_words)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/performance"))
    parser.add_argument("--predictor", type=Path, default=Path("results/cnn_mapping/cycle_predictor.json"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    frozen = args.predictor.read_bytes()
    model = CyclePredictor(**json.loads(frozen))
    workloads = dict(resnet50=tuple(resnet50_layers(1)), vgg16=tuple(vgg16_layers()),
                     decoder_prefill=tuple(decoder_layers(256)), decoder_decode=tuple(decoder_layers(1)))
    print("Measuring reference, optimized, and cached planning", flush=True)
    latency = list(benchmark_latency(workloads, model))
    write_csv(args.output / "planning.csv", latency)
    print("Measuring decoder context buckets", flush=True)
    buckets = list(benchmark_buckets(model))
    write_csv(args.output / "buckets.csv", buckets)
    print("Measuring unicast and multicast", flush=True)
    multicast = list(benchmark_multicast(workloads))
    write_csv(args.output / "multicast.csv", multicast)
    sources = ("scripts/benchmarks/benchmark_performance.py", "systolic/fast_scheduler.py", "systolic/scheduler.py",
               "systolic/fabric.py", "systolic/model.py")
    root = REPO_ROOT
    manifest = dict(runtime_seconds=round(perf_counter() - start, 2), predictor_sha256=sha256(frozen).hexdigest(),
                    source_sha256_normalized_lf={name: sha256((root / name).read_text(
                        encoding="utf-8").encode()).hexdigest() for name in sources},
                    rows={"planning": len(latency), "buckets": len(buckets), "multicast": len(multicast)})
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote performance results in {manifest['runtime_seconds']} seconds", flush=True)


if __name__ == "__main__":
    main()
