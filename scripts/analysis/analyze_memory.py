"""Compare individually tuned baselines and charge a multicast routing penalty."""
import argparse
from collections import Counter
from pathlib import Path

from scripts.benchmarks.benchmark_generalization import decoder_layers, vgg16_layers
from scripts.benchmarks.benchmark_learned import dimensions, execution_cost, read_csv
from scripts.benchmarks.benchmark_memory import SCENARIOS, SWITCH
from scripts.benchmarks.benchmark_scheduler import write_csv
from systolic.cnn import resnet50_layers
from systolic.fast_scheduler import optimal_plans_fast
from systolic.scheduler import geometry


def model_workloads():
    return dict(resnet50=tuple(resnet50_layers(1)), vgg16=tuple(vgg16_layers()),
                decoder_prefill=tuple(decoder_layers(256)), decoder_decode=tuple(decoder_layers(1)))


def tuned_comparison(rows):
    for scenario in SCENARIOS:
        for workload in dict.fromkeys(row["workload"] for row in rows):
            relevant = [row for row in rows if row["scenario"] == scenario and row["workload"] == workload]
            fixed = min((row for row in relevant if row["schedule"] == "fixed"),
                        key=lambda row: int(row["cycles"]))
            optimal = min((row for row in relevant if row["schedule"] == "optimal"),
                          key=lambda row: int(row["cycles"]))
            fixed_cycles, optimal_cycles = int(fixed["cycles"]), int(optimal["cycles"])
            yield dict(scenario=scenario, workload=workload,
                       fixed_policy=fixed["policy"], fixed_cycles=fixed_cycles,
                       optimal_policy=optimal["policy"], optimal_cycles=optimal_cycles,
                       speedup_vs_tuned_fixed=fixed_cycles / optimal_cycles)


def layer_tuned_comparison(rows):
    """Give both architectures free memory-policy selection at each GEMM boundary."""
    costs = {}
    for row in rows:
        plan = row["plan"]
        options = costs.setdefault((row["scenario"], dimensions(row)), {})
        cycles = int(row["cycles"])
        if plan not in options or cycles < options[plan][0]:
            options[plan] = (cycles, row["policy"])
    workloads = model_workloads()
    for scenario in SCENARIOS:
        for workload, layers in workloads.items():
            settings = [costs[scenario, layer.shape] for layer in layers]
            timings = [{plan: cycles for plan, (cycles, _) in options.items()} for options in settings]
            fixed = ("combined",) * len(timings)
            optimal = optimal_plans_fast(timings, SWITCH)
            fixed_cycles, _ = execution_cost(fixed, timings, SWITCH)
            optimal_cycles, changes = execution_cost(optimal, timings, SWITCH)
            fixed_policies = Counter(options[plan][1] for plan, options in zip(fixed, settings, strict=True))
            optimal_policies = Counter(options[plan][1] for plan, options in zip(optimal, settings, strict=True))
            yield dict(scenario=scenario, workload=workload, fixed_cycles=fixed_cycles,
                       optimal_cycles=optimal_cycles, mode_changes=changes,
                       fixed_policy_counts=" | ".join(f"{policy}={count}" for policy, count
                                                     in sorted(fixed_policies.items())),
                       optimal_policy_counts=" | ".join(f"{policy}={count}" for policy, count
                                                       in sorted(optimal_policies.items())),
                       speedup_vs_layer_tuned_fixed=fixed_cycles / optimal_cycles)


def multicast_penalty(rows):
    workloads = model_workloads()
    profiles = {(row["scenario"], row["policy"], dimensions(row), row["plan"]): row for row in rows}
    for scenario in SCENARIOS:
        for plain, broadcast in (("reuse", "reuse_multicast"),
                                 ("double_reuse", "double_reuse_multicast")):
            for workload, layers in workloads.items():
                shapes = tuple(dict.fromkeys(layer.shape for layer in layers))
                lookup = {(shape, plan): (int(row["cycles"]), int(row["wave_steps"]))
                          for (case, policy, shape, plan), row in profiles.items()
                          if case == scenario and policy == broadcast and shape in shapes}
                tables = {shape: {plan: int(profiles[scenario, plain, shape, plan]["cycles"])
                                  for tile, plan in lookup if tile == shape} for shape in shapes}
                unicast = [tables[layer.shape] for layer in layers]
                baseline, _ = execution_cost(optimal_plans_fast(unicast, SWITCH), unicast, SWITCH)
                for penalty in (0, 4, 16, 32, 64):
                    # The penalty is charged on every split compute step in the
                    # multicast variant, even if that step shares no operand.
                    options = {}
                    for shape, entries in tables.items():
                        options[shape] = {}
                        for plan, cycles in entries.items():
                            broadcast_cycles, steps = lookup[shape, plan]
                            taxed = broadcast_cycles + (penalty * steps if geometry(plan) != "combined" else 0)
                            options[shape][plan] = min(cycles, taxed)
                    costs = [options[layer.shape] for layer in layers]
                    path = optimal_plans_fast(costs, SWITCH)
                    cycles, _ = execution_cost(path, costs, SWITCH)
                    if cycles > baseline:
                        raise RuntimeError("Optional multicast should preserve the unicast fallback")
                    yield dict(scenario=scenario, workload=workload, unicast_policy=plain,
                               split_wave_penalty=penalty, unicast_cycles=baseline,
                               optional_multicast_cycles=cycles, speedup=baseline / cycles)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results_memory"))
    args = parser.parse_args()
    profiles = read_csv(args.output / "profiles.csv")
    write_csv(args.output / "tuned_comparison.csv",
              list(tuned_comparison(read_csv(args.output / "comparison.csv"))))
    write_csv(args.output / "layer_tuned_comparison.csv", list(layer_tuned_comparison(profiles)))
    write_csv(args.output / "multicast_penalty.csv",
              list(multicast_penalty(profiles)))


if __name__ == "__main__":
    main()
