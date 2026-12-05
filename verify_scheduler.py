"""Check the sequence optimizer against exhaustive paths and measured costs."""
from itertools import product
from random import Random
import unittest

from systolic import Gemm
from systolic.fabric import Fabric, FabricConfig
from systolic.scheduler import Layer, SequenceScheduler, optimal_plans, transformer_layers


def brute_score(path, costs, switch, initial):
    geometries = [plan.split("/")[0] for plan in (initial, *path)]
    changes = sum(left != right for left, right in zip(geometries, geometries[1:]))
    return sum(layer[plan] for layer, plan in zip(costs, path)) + changes * switch, changes


class SchedulerTests(unittest.TestCase):
    def test_dynamic_programming_matches_brute_force(self):
        random = Random(42)
        options = ("combined", "split_cols", "split_cols/k2", "split_four")
        for _ in range(80):
            costs = [{plan: random.randint(1, 20) for plan in random.sample(
                options, random.randint(1, len(options)))}
                for _ in range(random.randint(1, 5))]
            switch = random.randint(0, 12)
            initial = random.choice(("combined", "split_four"))
            path = optimal_plans(costs, switch, initial)
            score = min(brute_score(path, costs, switch, initial) for path in product(*costs))
            self.assertEqual(brute_score(path, costs, switch, initial), score)

    def test_lookahead_and_free_k_plan_change(self):
        costs = [{"combined": 12, "split_four": 7},
                 {"combined": 20, "split_four/k2": 7},
                 {"combined": 20, "split_four": 8}]
        path = optimal_plans(costs, 6)
        self.assertEqual(path, ("split_four", "split_four/k2", "split_four"))
        self.assertEqual(brute_score(path, costs, 6, "combined"), (28, 1))
        expensive = [{"combined": 10, "split_four": 8}, {"combined": 1, "split_four": 100}]
        self.assertEqual(optimal_plans(expensive, 4), ("combined", "combined"))

    def test_schedule_profiles_and_transition_accounting(self):
        config = FabricConfig(4, 4, 16, 16, io_words_per_cycle=8, switch_cycles=3)
        scheduler = SequenceScheduler(Fabric(config))
        layers = [Layer("a", Gemm(4, 2, 4)), Layer("b", Gemm(4, 2, 4)),
                  Layer("tail", Gemm(5, 4, 5))]
        split = scheduler.schedule(layers, "always_split")
        self.assertEqual(len(scheduler.profiles), 2)
        self.assertEqual(split["mode_changes"], 1)
        self.assertEqual([step["switch_cycles"] for step in split["steps"]], [3, 0, 0])
        self.assertEqual(split["cycles"], split["run_cycles"] + 3)
        self.assertEqual(split["steps"][-1]["finish_cycle"], split["cycles"])
        fixed = scheduler.schedule(layers, "fixed", initial_mode="split_four")
        self.assertEqual([step["switch_cycles"] for step in fixed["steps"]], [3, 0, 0])
        optimum = scheduler.schedule(layers)
        greedy = scheduler.schedule(layers, "greedy")
        self.assertLessEqual(optimum["cycles"], min(greedy["cycles"], split["cycles"]))
        free = scheduler.schedule(layers, switch_cycles=0)
        self.assertEqual(free["cycles"], sum(min(scheduler.profile(layer.shape).values())
                                             for layer in layers))

    def test_transformer_order_and_shape(self):
        layers = tuple(transformer_layers(1, 129, blocks=2, hidden=16, heads=2, feed_forward=32))
        self.assertEqual(len(layers), 16)
        self.assertEqual(layers[0], Layer("block1.qkv", Gemm(1, 16, 48)))
        self.assertEqual(layers[1], Layer("block1.head1.scores", Gemm(1, 8, 129)))
        self.assertEqual(layers[2], Layer("block1.head1.values", Gemm(1, 129, 8)))
        self.assertEqual(layers[-1], Layer("block2.ff_down", Gemm(1, 32, 16)))
        with self.assertRaises(ValueError):
            list(transformer_layers(129, 128))

    def test_invalid_schedule(self):
        scheduler = SequenceScheduler(Fabric(FabricConfig(4, 4, 4, 4)))
        layers = [Layer("a", Gemm(1, 1, 1))]
        with self.assertRaises(ValueError):
            scheduler.schedule([])
        with self.assertRaises(ValueError):
            scheduler.schedule(layers, "always_split")
        with self.assertRaises(ValueError):
            scheduler.schedule(layers, switch_cycles=-1)


if __name__ == "__main__":
    unittest.main()
