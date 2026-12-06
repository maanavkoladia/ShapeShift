"""Convert measured RTL overheads into a ShapeShift timing break-even check."""
import argparse
import csv
from math import isfinite
from pathlib import Path
import sys

from scripts.analysis.analyze_memory import model_workloads
from scripts.benchmarks.benchmark_learned import dimensions, execution_cost, read_csv
from scripts.benchmarks.benchmark_memory import POLICIES, SCENARIOS
from systolic.fast_scheduler import optimal_plans_fast
from systolic.scheduler import geometry


SWEEP = {
    "simulator_reference": (16, 0),
    "moderate_overhead": (64, 16),
    "high_overhead": (256, 64),
}


def plan_costs(rows, memory_policies, multicast_cycles):
    tables = {}
    for row in rows:
        if row["policy"] not in memory_policies:
            continue
        plan = row["plan"]
        cycles = int(row["cycles"])
        if row["policy"].endswith("_multicast") and geometry(plan) != "combined":
            cycles += int(row["wave_steps"]) * multicast_cycles
        options = tables.setdefault((row["scenario"], dimensions(row)), {})
        if plan not in options or cycles < options[plan]:
            options[plan] = cycles
    return tables


def clock_budget(fixed_cycles, adaptive_cycles, fixed_mhz, adaptive_mhz, planning_ms):
    # 1 MHz = 1,000 cycles/ms.
    ratio = adaptive_cycles / fixed_cycles
    result = dict(break_even_clock_ratio=ratio,
                  clock_loss_budget_pct=100 * (1 - ratio))
    if fixed_mhz is None:
        return result
    fixed_ms = fixed_cycles / (fixed_mhz * 1000)
    time_available = fixed_ms - planning_ms
    result.update(fixed_ms=fixed_ms, planning_ms=planning_ms,
                  minimum_adaptive_mhz=adaptive_cycles / (time_available * 1000)
                  if time_available > 0 else None)
    if adaptive_mhz is not None:
        adaptive_ms = adaptive_cycles / (adaptive_mhz * 1000) + planning_ms
        result.update(adaptive_total_ms=adaptive_ms, time_speedup=fixed_ms / adaptive_ms,
                      adaptive_faster=adaptive_ms < fixed_ms)
    return result


def compare(rows, cases, memory_policies, fixed_mhz=None, adaptive_mhz=None, planning_ms=0):
    workloads = model_workloads()
    for name, (switch, multicast) in cases.items():
        tables = plan_costs(rows, memory_policies, multicast)
        for scenario in SCENARIOS:
            for workload, layers in workloads.items():
                costs = [tables[scenario, layer.shape] for layer in layers]
                fixed_cycles = sum(options["combined"] for options in costs)
                path = optimal_plans_fast(costs, switch)
                adaptive_cycles, switches = execution_cost(path, costs, switch)
                if adaptive_cycles > fixed_cycles:
                    raise RuntimeError("Optimized schedule cannot exceed its combined fallback")
                yield dict(case=name, scenario=scenario, workload=workload, switch_cycles=switch,
                           multicast_cycles_per_split_step=multicast, fixed_cycles=fixed_cycles,
                           adaptive_cycles=adaptive_cycles, mode_changes=switches,
                           **clock_budget(fixed_cycles, adaptive_cycles, fixed_mhz,
                                          adaptive_mhz, planning_ms))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profiles", type=Path, default=Path("results_memory/profiles.csv"))
    parser.add_argument("--switch-cycles", type=int, default=16,
                        help="Extra mode-switch cycles after the modeled wave has drained")
    parser.add_argument("--multicast-cycles", type=int, default=0,
                        help="Additional cycles per split K step when multicast is enabled")
    parser.add_argument("--memory-policy", choices=tuple(POLICIES), action="append",
                        help="Repeat to limit both architectures to available memory policies")
    parser.add_argument("--fixed-mhz", type=float)
    parser.add_argument("--adaptive-mhz", type=float)
    parser.add_argument("--planning-ms", type=float, default=0, help="Extra adaptive wall time per workload")
    parser.add_argument("--sweep", action="store_true", help="Use the three preset overhead cases")
    parser.add_argument("--output", type=Path, help="Write CSV here. Otherwise use standard output.")
    args = parser.parse_args()
    if args.switch_cycles < 0 or args.multicast_cycles < 0:
        parser.error("Cycle costs must be nonnegative")
    for frequency in (args.fixed_mhz, args.adaptive_mhz):
        if frequency is not None and (not isfinite(frequency) or frequency <= 0):
            parser.error("Clock frequencies must be finite and positive")
    if not isfinite(args.planning_ms) or args.planning_ms < 0:
        parser.error("Planning time must be finite and nonnegative")
    if args.fixed_mhz is None and (args.adaptive_mhz is not None or args.planning_ms):
        parser.error("Provide the fixed clock when supplying an adaptive clock or planning time")
    cases = SWEEP if args.sweep else {"inputs": (args.switch_cycles, args.multicast_cycles)}
    try:
        result = list(compare(read_csv(args.profiles), cases, set(args.memory_policy or POLICIES),
                              args.fixed_mhz, args.adaptive_mhz, args.planning_ms))
        if args.output is not None:
            with args.output.open("w", newline="", encoding="utf-8") as output:
                writer = csv.DictWriter(output, fieldnames=list(result[0]))
                writer.writeheader()
                writer.writerows(result)
        else:
            writer = csv.DictWriter(sys.stdout, fieldnames=list(result[0]))
            writer.writeheader()
            writer.writerows(result)
    except (KeyError, OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
