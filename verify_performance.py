"""Check solver equivalence, cache keys, and shared operand accounting."""
from random import Random
import unittest

from systolic import Gemm
from systolic.fabric import Fabric, FabricConfig
from systolic.fast_scheduler import PlanCache, optimal_plans_fast
from systolic.scheduler import geometry, optimal_plans


def score(path, costs, switch, initial):
    current = initial
    cycles = changes = 0
    for plan, row in zip(path, costs, strict=True):
        changed = current != geometry(plan)
        cycles += row[plan] + changed * switch
        changes += changed
        current = geometry(plan)
    return cycles, changes


class PerformanceTests(unittest.TestCase):
    def test_fast_solver_matches_reference_on_repeated_and_irregular_inputs(self):
        rng = Random(14)
        plans = ("combined", "split_rows", "split_rows/k2", "split_cols",
                 "split_cols/k2", "split_four", "split_four/k2", "split_four/k4")
        for test in range(160):
            block = [{plan: rng.randint(1, 100) for plan in rng.sample(plans, rng.randint(1, len(plans)))}
                     for _ in range(rng.randint(1, 16))]
            costs = block * rng.randint(1, 12)
            if test % 3 == 0:
                costs += [{"combined": 20, "split_four": 12}]
            initial = rng.choice(("combined", "split_four", "split_cols", "split_rows"))
            switch = rng.choice((0, 1, 16, 128, 512))
            reference = optimal_plans(costs, switch, initial)
            fast = optimal_plans_fast(costs, switch, initial)
            self.assertEqual(score(fast, costs, switch, initial),
                             score(reference, costs, switch, initial))

    def test_cache_reuses_path_and_keys_include_switch_and_initial_mode(self):
        calls = []

        def profile(shape):
            calls.append(shape)
            return {"combined": 10, "split_rows": 5}

        shape = Gemm(1, 1, 1)
        cache = PlanCache(profile)
        shapes = (shape, shape)
        self.assertEqual(cache.plan(shapes, 0), ("split_rows", "split_rows"))
        self.assertEqual(cache.plan(shapes, 0), ("split_rows", "split_rows"))
        self.assertEqual(calls, [shape])
        self.assertEqual(cache.plan(shapes, 12), ("combined", "combined"))
        self.assertEqual(cache.plan(shapes, 12, "split_rows"), ("split_rows", "split_rows"))

    def test_multicast_counts_a_and_b_once_per_round(self):
        fabric = Fabric(FabricConfig(4, 4, 16, 16, io_words_per_cycle=10))
        shape = Gemm(4, 2, 4)
        a = [[i + j for j in range(shape.k)] for i in range(shape.m)]
        b = [[i - j for j in range(shape.n)] for i in range(shape.k)]
        ordinary = fabric.run(shape, "split_four", a, b)
        shared = fabric.run(shape, "split_four", a, b, multicast=True)
        self.assertEqual(ordinary["output"], shared["output"])
        self.assertEqual(shared["summary"], fabric.run(shape, "split_four", multicast=True)["summary"])
        self.assertEqual(shared["summary"]["shared_input_words"], 16)
        self.assertEqual(ordinary["summary"]["io_cycles"], 6)
        self.assertEqual(shared["summary"]["io_cycles"], 4)
        for field in ("compute_cycles", "weights_in", "activations_in", "useful_macs"):
            self.assertEqual(ordinary["summary"][field], shared["summary"][field])

    def test_multicast_separates_k_shards_and_clears_after_each_round(self):
        fabric = Fabric(FabricConfig(4, 4, 16, 16, io_words_per_cycle=2))
        shape = Gemm(5, 4, 2)
        summary = fabric.run(shape, "split_four/k2", multicast=True)["summary"]
        self.assertEqual(summary["rounds"], 2)
        self.assertEqual(summary["shared_input_words"], 36)
        self.assertEqual(summary["weights_in"] + summary["activations_in"], 44)
        combined = fabric.run(shape, multicast=True)["summary"]
        self.assertEqual(combined["shared_input_words"],
                         combined["weights_in"] + combined["activations_in"])


if __name__ == "__main__":
    unittest.main()
