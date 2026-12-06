"""Measure fixed, always-split, mapped and enumerated plans on separate workload sets."""
import argparse
import csv
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

from scripts import REPO_ROOT
from systolic import Config, Gemm, Simulator
from systolic.fabric import Fabric, FabricConfig
from systolic.mapper import ModeMapper


CALIBRATION = {
    "tiny": (16, 32, 32),
    "short": (16, 128, 128),
    "half_depth": (128, 64, 128),
    "half_width": (128, 128, 64),
    "aligned": (128, 128, 128),
    "square_medium": (512, 512, 512),
    "shallow": (512, 32, 256),
    "skinny": (512, 512, 16),
    "tall_k": (64, 2048, 128),
    "tail": (257, 257, 257),
    "projection_short": (32, 4096, 4096),
    "projection_long": (1024, 4096, 4096),
}
HELD_OUT = {
    "first_split": (256, 64, 128),
    "aligned_control": (256, 256, 256),
    "m_tail": (129, 128, 128),
    "k_tail": (128, 129, 128),
    "n_tail": (128, 128, 129),
    "below_64": (63, 63, 63),
    "above_64": (65, 65, 65),
    "short_stream": (8, 256, 256),
    "narrow_projection": (512, 256, 32),
    "shallow_wide": (128, 32, 512),
    "irregular": (197, 300, 71),
    "deep_reduction": (32, 1024, 64),
    "k_one": (32, 1, 33),
    "decode_projection": (1, 4096, 4096),
    "long_projection": (2048, 4096, 4096),
}
SCENARIOS = {
    "ideal_io": FabricConfig(),
    "io128": FabricConfig(io_words_per_cycle=128, switch_cycles=16),
    "io32": FabricConfig(io_words_per_cycle=32, switch_cycles=16),
    "slow_reduction": FabricConfig(io_words_per_cycle=128, switch_cycles=16,
                                   reduction_adds_per_cycle=16),
}


def verify_first_split():
    shape = Gemm(*HELD_OUT["first_split"])
    a = [[(i - 2 * k) % 7 - 3 for k in range(shape.k)] for i in range(shape.m)]
    b = [[(k + j) % 5 - 2 for j in range(shape.n)] for k in range(shape.k)]
    original = Simulator(Config(128, 128, 128)).run(shape, a, b)
    fabric = Fabric(SCENARIOS["io128"])
    for plan in fabric.plans(shape):
        numeric = fabric.run(shape, plan, a, b)
        if numeric["output"] != original["output"]:
            raise RuntimeError(f"Incorrect output for first split on {plan}")
        if numeric["summary"] != fabric.run(shape, plan)["summary"]:
            raise RuntimeError(f"Numeric and shape-only counters differ on {plan}")
        if plan == "combined" and numeric["summary"]["compute_cycles"] != original["summary"]["cycles"]:
            raise RuntimeError("Combined plan diverged from the fixed baseline")
    return {"case": "first_split", "shape": asdict(shape), "plans_passed": list(fabric.plans(shape))}


def measure(fabric, workloads):
    for name, dims in workloads.items():
        shape = Gemm(*dims)
        yield name, shape, {plan: fabric.run(shape, plan)["summary"] for plan in fabric.plans(shape)}


def timings(results):
    return {plan: summary["cycles"] for plan, summary in results.items()}


def summarize(rows):
    fixed = sum(row["combined_cycles"] for row in rows)
    totals = {name: sum(row[f"{name}_cycles"] for row in rows)
              for name in ("combined", "always_split", "mapper", "oracle")}
    return {
        "held_out_cases": len(rows),
        "total_cycles": totals,
        "aggregate_speedup": {name: fixed / cycles for name, cycles in totals.items()},
        "oracle_improvements": sum(row["oracle_cycles"] < row["combined_cycles"] for row in rows),
        "mapper_improvements": sum(row["mapper_cycles"] < row["combined_cycles"] for row in rows),
        "mapper_regressions": sum(row["mapper_cycles"] > row["combined_cycles"] for row in rows),
        "mapper_optimal": sum(row["mapper_cycles"] == row["oracle_cycles"] for row in rows),
        "worst_mapper_slowdown": max(row["mapper_cycles"] / row["combined_cycles"] for row in rows),
    }


def benchmark():
    if set(CALIBRATION.values()) & set(HELD_OUT.values()):
        raise RuntimeError("Calibration and held-out workloads overlap")
    checked = verify_first_split()
    comparisons, measurements, summaries = [], [], {}
    for scenario, config in SCENARIOS.items():
        print(f"Measuring {scenario}", flush=True)
        fabric = Fabric(config)
        calibration = list(measure(fabric, CALIBRATION))
        mapper = ModeMapper(config, [(shape, timings(results)) for _, shape, results in calibration])
        held_out = list(measure(fabric, HELD_OUT))
        for group, cases in (("calibration", calibration), ("held_out", held_out)):
            for name, shape, results in cases:
                for result in results.values():
                    row = dict(scenario=scenario, group=group, case=name, **asdict(shape))
                    row.update({key: value for key, value in result.items() if key not in ("shape", "core")})
                    row.update(result["core"])
                    measurements.append(row)

        rows = []
        for name, shape, results in held_out:
            cycles = timings(results)
            choices = tuple(cycles)
            oracle = min(choices, key=cycles.__getitem__)
            selected = mapper.select(shape, choices)
            baseline = cycles["combined"]
            rows.append(dict(scenario=scenario, case=name, **asdict(shape),
                             combined_cycles=baseline, always_split_cycles=cycles["split_four"],
                             mapper_plan=selected, mapper_cycles=cycles[selected],
                             oracle_plan=oracle, oracle_cycles=cycles[oracle],
                             mapper_speedup=baseline / cycles[selected],
                             oracle_speedup=baseline / cycles[oracle],
                             split_vs_combined_slack_cycles=baseline - min(
                                 value for plan, value in cycles.items() if plan != "combined")))
        comparisons.extend(rows)
        summaries[scenario] = {"config": asdict(config), **summarize(rows)}

    root = REPO_ROOT
    sources = ("systolic/model.py", "systolic/fabric.py", "systolic/mapper.py", "scripts/benchmarks/benchmark_fabric.py")
    report = {
        "numeric_validation": checked,
        "calibration_cases": len(CALIBRATION),
        "scenarios": {name: {"config": asdict(SCENARIOS[name]), **summary}
                      for name, summary in summaries.items()},
        "source_sha256_normalized_lf": {
            path: sha256((root / path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            for path in sources
        },
    }
    return report, comparisons, measurements


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/fabric"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    report, comparisons, measurements = benchmark()
    report["runtime_seconds"] = round(perf_counter() - started, 2)
    write_csv(args.output / "comparison.csv", comparisons)
    write_csv(args.output / "all_plans.csv", measurements)
    (args.output / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(measurements)} plan measurements and {len(comparisons)} comparisons "
          f"to {args.output} in {report['runtime_seconds']} seconds")


if __name__ == "__main__":
    main()
