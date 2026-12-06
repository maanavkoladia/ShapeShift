"""Find which extra geometries earn their keep under a routing penalty."""
import argparse
from pathlib import Path

from scripts.benchmarks.benchmark_learned import dimensions, execution_cost, read_csv
from scripts.benchmarks.benchmark_partitions import MEMORY_CASES, candidates, fine_workloads
from scripts.benchmarks.benchmark_scheduler import write_csv
from systolic.fast_scheduler import optimal_plans_fast
from systolic.scheduler import geometry


def cycle_total(shapes, costs):
    tables = [costs[shape] for shape in shapes]
    path = optimal_plans_fast(tables, 16)
    return execution_cost(path, tables, 16)[0]


def replay(rows):
    workloads = fine_workloads()
    data = {scenario: {} for scenario in MEMORY_CASES}
    for row in rows:
        if row["wave_divisor"] != "1":
            continue
        profiles = data[row["study"]].setdefault(dimensions(row), {})
        profiles[row["plan"], row["memory_policy"], 1] = {
            "cycles": int(row["cycles"]), "wave_steps": int(row["wave_steps"]),
        }
    for scenario, library in data.items():
        legacy, _ = candidates(library, "legacy", (1,))
        new_modes = sorted({geometry(plan) for options in library.values()
                            for plan, _, _ in options if geometry(plan).startswith("grid_")})
        shapes_by_workload = {name: tuple(layer.shape for layer in layers)
                              for name, layers in workloads.items()}
        baseline = {name: cycle_total(shapes, legacy) for name, shapes in shapes_by_workload.items()}
        for penalty in (0, 4, 16, 32, 64):
            # Existing modes and unicast fallback remain available. The new
            # path pays this extra cost per K step even if it does not multicast.
            charged = {
                shape: {key: dict(profile, cycles=profile["cycles"] + (
                    penalty * profile["wave_steps"] if geometry(key[0]).startswith("grid_") else 0))
                        for key, profile in options.items()}
                for shape, options in library.items()
            }
            fine, _ = candidates(charged, "fine", (1,))
            for mode in ("all_fine", *new_modes):
                choices = {shape: {plan: cycles for plan, cycles in options.items()
                                   if mode == "all_fine" or not geometry(plan).startswith("grid_")
                                   or geometry(plan) == mode}
                           for shape, options in fine.items()}
                for workload, shapes in shapes_by_workload.items():
                    cycles = cycle_total(shapes, choices)
                    if cycles > baseline[workload]:
                        raise RuntimeError("Legacy fallback should remain available")
                    yield dict(scenario=scenario, workload=workload, extra_geometry=mode,
                               fine_step_penalty=penalty, legacy_cycles=baseline[workload],
                               cycles=cycles, fewer_cycles_vs_legacy=1 - cycles / baseline[workload])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/partitions"))
    args = parser.parse_args()
    rows = list(replay(read_csv(args.output / "fine_profiles.csv")))
    write_csv(args.output / "geometry_sensitivity.csv", rows)
    print(f"Wrote {len(rows)} geometry sensitivity comparisons")


if __name__ == "__main__":
    main()
