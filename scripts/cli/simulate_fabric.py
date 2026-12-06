"""Inspect completion cycles for the legal plans on a single GEMM."""
import argparse
import csv
from dataclasses import asdict
import json
from pathlib import Path

from systolic import Gemm
from systolic.fabric import Fabric, FabricConfig
from systolic.mapper import ModeMapper


def load_mapper(directory, config):
    with (directory / "summary.json").open(encoding="utf-8") as report_file:
        report = json.load(report_file)
    scenario = next((name for name, spec in report["scenarios"].items()
                     if spec["config"] == asdict(config)), None)
    if scenario is None:
        raise ValueError("The calibration report does not cover these fabric settings")
    samples = {}
    with (directory / "all_plans.csv").open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            if row["scenario"] == scenario and row["group"] == "calibration":
                shape = Gemm(int(row["m"]), int(row["k"]), int(row["n"]))
                samples.setdefault(shape, {})[row["plan"]] = int(row["cycles"])
    if not samples:
        raise ValueError(f"No calibration samples found for {scenario}")
    return ModeMapper(config, samples.items())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for axis in ("m", "k", "n"):
        parser.add_argument(f"--{axis}", required=True, type=int)
    parser.add_argument("--plan", default="all", help="Plan to simulate, or all, best, or mapped")
    parser.add_argument("--calibration", type=Path, default=Path("results_fabric"),
                        help="Benchmark directory for the mapped plan")
    parser.add_argument("--a-buffer-words", type=int, default=16384)
    parser.add_argument("--out-buffer-words", type=int, default=16384)
    parser.add_argument("--io-words-per-cycle", type=int, help="Shared input/output rate")
    parser.add_argument("--switch-cycles", type=int, default=0)
    parser.add_argument("--reduction-adds-per-cycle", type=int, default=128)
    parser.add_argument("--multicast", action="store_true", help="Share identical input slices per round")
    args = parser.parse_args()
    try:
        shape = Gemm(args.m, args.k, args.n)
        fabric = Fabric(FabricConfig(a_buffer_words=args.a_buffer_words,
                                     out_buffer_words=args.out_buffer_words,
                                     io_words_per_cycle=args.io_words_per_cycle,
                                     switch_cycles=args.switch_cycles,
                                     reduction_adds_per_cycle=args.reduction_adds_per_cycle))
        legal = fabric.plans(shape)
        if args.plan == "mapped":
            if args.multicast:
                raise ValueError("Mapped mode requires multicast-specific calibration")
            mapper = load_mapper(args.calibration, fabric.config)
            plans = (mapper.select(shape, legal),)
        else:
            plans = legal if args.plan in ("all", "best") else (args.plan,)
        results = [fabric.run(shape, plan, multicast=args.multicast)["summary"] for plan in plans]
        if args.plan == "best":
            results = [min(results, key=lambda summary: summary["cycles"])]
    except (ValueError, OSError, KeyError) as error:
        parser.error(str(error))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
