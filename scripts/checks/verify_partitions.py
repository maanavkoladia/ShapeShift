"""Check fine geometry, exact arithmetic, buffer budgets, and matched costs."""
from random import Random
import unittest

from scripts.benchmarks.benchmark_learned import execution_cost
from scripts.benchmarks.benchmark_partitions import candidates
from systolic import Gemm
from systolic.fabric import Fabric, FabricConfig
from systolic.fast_scheduler import optimal_plans_fast
from systolic.memory import MemoryConfig, MemoryFabric
from systolic.scheduler import optimal_plans


class PartitionTests(unittest.TestCase):
    def test_fine_grid_superset_preserves_old_options(self):
        shape = Gemm(7, 9, 7)
        config = FabricConfig(8, 8, 64, 64)
        legacy, fine = Fabric(config), Fabric(config, partition_grid=4)
        self.assertEqual(len(fine.plans(shape)), 23)
        self.assertEqual(fine.plans(shape)[:8], legacy.plans(shape))
        self.assertEqual(fine.plan_spec(shape, "grid_4x4").core.rows, 2)
        self.assertEqual(fine.plan_spec(shape, "grid_4x4").cores, 16)
        for plan in legacy.plans(shape):
            self.assertEqual(fine.plan_spec(shape, plan), legacy.plan_spec(shape, plan))
            self.assertEqual(fine.run(shape, plan)["summary"], legacy.run(shape, plan)["summary"])
        with self.assertRaises(ValueError):
            Fabric(FabricConfig(6, 8, 48, 48), partition_grid=4)
        with self.assertRaises(ValueError):
            Fabric(config, wave_divisor=0)

    def test_all_fine_plans_assemble_exact_gemm(self):
        shape = Gemm(7, 9, 7)
        config = FabricConfig(8, 8, 64, 64)
        fabric = Fabric(config, partition_grid=4, wave_divisor=2)
        a = [[(i - j) % 7 - 3 for j in range(shape.k)] for i in range(shape.m)]
        b = [[(i + j) % 9 - 4 for j in range(shape.n)] for i in range(shape.k)]
        expected = [[sum(a[i][k] * b[k][j] for k in range(shape.k))
                     for j in range(shape.n)] for i in range(shape.m)]
        for plan in fabric.plans(shape):
            with self.subTest(plan=plan):
                answer = fabric.run(shape, plan, a, b)
                self.assertEqual(answer["output"], expected)
                self.assertEqual(answer["summary"]["physical_pes"], 64)
                self.assertEqual(answer["summary"], fabric.run(shape, plan)["summary"])

    def test_fine_memory_keeps_matched_physical_budgets_and_safe_wave_limit(self):
        shape = Gemm(7, 9, 7)
        config = FabricConfig(8, 8, 64, 64)
        memory = MemoryConfig(4, 8, weight_cache_words=64, reuse=True,
                              double_buffer=True, multicast=True)
        full = MemoryFabric(memory, config, partition_grid=4)
        half = MemoryFabric(memory, config, partition_grid=4, wave_divisor=2)
        for plan in full.plans(shape):
            with self.subTest(plan=plan):
                result = half.run(shape, plan)
                self.assertEqual(result["a_wave_rows"],
                                 max(1, full.fabric.plan_spec(shape, plan).core.wave_rows // 2))
                self.assertLessEqual(result["a_buffer_words"], 64)
                self.assertLessEqual(result["out_buffer_words"], 64)
                self.assertEqual(result["weight_cache_words"], 64)
                self.assertEqual(result["weight_staging_words"], 64)
                self.assertEqual(result["useful_macs"], 7 * 9 * 7)
                self.assertEqual(result["backing_output_words"], 49)

    def test_candidate_filters_preserve_fixed_and_charge_split_multicast(self):
        shape = Gemm(1, 4, 1)
        library = {shape: {
            ("combined", "reuse_multicast", 1): dict(cycles=110, wave_steps=4),
            ("combined", "reuse", 2): dict(cycles=105, wave_steps=4),
            ("split_rows", "reuse", 1): dict(cycles=90, wave_steps=4),
            ("grid_4x1", "reuse_multicast", 1): dict(cycles=20, wave_steps=4),
        }}
        fixed, _ = candidates(library, "fixed", (1, 2))
        legacy, _ = candidates(library, "legacy", (1,))
        fine, _ = candidates(library, "fine", (1,))
        self.assertEqual(fixed[shape], {"combined": 105})
        self.assertEqual(legacy[shape], {"combined": 110, "split_rows": 90})
        self.assertEqual(fine[shape]["grid_4x1"], 84)

    def test_fast_solver_tracks_all_nine_geometries(self):
        fabric = Fabric(partition_grid=4)
        rng = Random(34)
        for _ in range(50):
            block = []
            for _ in range(rng.randint(1, 9)):
                shape = Gemm(7, rng.randint(1, 9), 3)
                block.append({plan: rng.randint(100, 200) for plan in fabric.plans(shape)})
            costs = block * rng.randint(1, 6)
            switch = rng.choice((16, 128))
            reference = optimal_plans(costs, switch)
            optimized = optimal_plans_fast(costs, switch)
            self.assertEqual(execution_cost(optimized, costs, switch),
                             execution_cost(reference, costs, switch))


if __name__ == "__main__":
    unittest.main()
