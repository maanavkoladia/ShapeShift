"""Schedule an ordered JSON GEMM list or an illustrative Transformer."""
import argparse
import json
from pathlib import Path

from systolic import Gemm
from systolic.fabric import Fabric, FabricConfig
from systolic.learned_cost import CyclePredictor
from systolic.scheduler import Layer, POLICIES, SequenceScheduler, transformer_layers


def read_workload(path):
    with path.open(encoding="utf-8") as workload:
        rows = json.load(workload)
    if not isinstance(rows, list) or any(
        not isinstance(row, dict) or not isinstance(row.get("name"), str) or not row["name"]
        for row in rows
    ):
        raise ValueError("Workload must be a JSON array of named GEMMs")
    return tuple(Layer(row["name"], Gemm(row["m"], row["k"], row["n"])) for row in rows)


class PredictedScheduler(SequenceScheduler):
    def __init__(self, fabric, predictor):
        super().__init__(fabric)
        self.predictor = predictor

    def profile(self, shape):
        if shape not in self.profiles:
            self.profiles[shape] = {
                plan: self.predictor.predict(shape, plan, self.fabric.config.io_words_per_cycle)
                for plan in self.fabric.plans(shape)
            }
        return self.profiles[shape].copy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    workload = parser.add_mutually_exclusive_group()
    workload.add_argument("--workload", type=Path, help="Ordered JSON array of name, m, k, n objects")
    workload.add_argument("--phase", choices=("prefill", "decode"), default="prefill")
    parser.add_argument("--context", type=int, default=128)
    parser.add_argument("--blocks", type=int, default=12)
    parser.add_argument("--hidden", type=int, default=768)
    parser.add_argument("--heads", type=int, default=12)
    parser.add_argument("--feed-forward", type=int, default=3072)
    parser.add_argument("--policy", choices=POLICIES + ("all",), default="all")
    parser.add_argument("--io-words-per-cycle", type=int)
    parser.add_argument("--switch-cycles", type=int, default=16)
    parser.add_argument("--reduction-adds-per-cycle", type=int, default=128)
    parser.add_argument("--multicast", action="store_true", help="Share identical input slices per round")
    parser.add_argument("--predictor", type=Path, help="Load learned costs instead of profiling plans")
    parser.add_argument("--initial-mode", default="combined")
    parser.add_argument("--steps", action="store_true", help="Include the per-GEMM schedule")
    args = parser.parse_args()
    try:
        if args.workload:
            layers = read_workload(args.workload)
        else:
            tokens = args.context if args.phase == "prefill" else 1
            layers = tuple(transformer_layers(tokens, args.context, blocks=args.blocks,
                                              hidden=args.hidden, heads=args.heads,
                                              feed_forward=args.feed_forward))
        fabric = Fabric(FabricConfig(io_words_per_cycle=args.io_words_per_cycle,
                                     switch_cycles=args.switch_cycles,
                                     reduction_adds_per_cycle=args.reduction_adds_per_cycle))
        if args.predictor is not None:
            if args.multicast or args.io_words_per_cycle not in (32, 128) or args.reduction_adds_per_cycle != 128:
                raise ValueError("The saved predictor covers unicast with I/O 32 or 128 and reduction rate 128")
            predictor = CyclePredictor(**json.loads(args.predictor.read_text(encoding="utf-8")))
            scheduler = PredictedScheduler(fabric, predictor)
        else:
            scheduler = SequenceScheduler(fabric, multicast=args.multicast)
        policies = POLICIES if args.policy == "all" else (args.policy,)
        schedules = [scheduler.schedule(layers, policy, initial_mode=args.initial_mode)
                     for policy in policies]
        for schedule in schedules:
            schedule["cycle_source"] = "predicted" if args.predictor else "measured"
    except (ValueError, TypeError, KeyError, OSError) as error:
        parser.error(str(error))
    if not args.steps:
        for schedule in schedules:
            del schedule["steps"]
    print(json.dumps(schedules, indent=2))


if __name__ == "__main__":
    main()
