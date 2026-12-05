"""Check two-interface traffic, reuse, and overlap against hand-counted cases."""
import unittest

from systolic import Gemm, Simulator, Config
from systolic.fabric import FabricConfig, ceildiv
from systolic.memory import MemoryConfig, MemoryFabric


class MemoryTests(unittest.TestCase):
    def test_stationary_weight_reuse_across_consecutive_m_waves(self):
        shape = Gemm(8, 4, 4)
        config = FabricConfig(4, 4, 16, 16)
        cold = MemoryFabric(MemoryConfig(4, 4, 3, 16), config).run(shape, "combined")
        warm = MemoryFabric(MemoryConfig(4, 4, 3, 16, reuse=True), config).run(shape, "combined")
        self.assertEqual(cold["cycles"], 88)
        self.assertEqual(warm["cycles"], 76)
        self.assertEqual(cold["compute_cycles"], Simulator(Config(4, 4, 4)).run(shape)["summary"]["cycles"])
        self.assertEqual(warm["retained_weight_waves"], 1)
        self.assertEqual(warm["core_b_words"], 16)
        self.assertEqual(cold["backing_b_words"], 32)
        self.assertEqual(warm["backing_b_words"], 16)
        self.assertEqual(warm["backing_a_words"], cold["backing_a_words"])
        self.assertEqual(warm["backing_output_words"], 32)

    def test_shared_cache_is_distinct_from_stationary_weights(self):
        shape = Gemm(8, 8, 4)
        config = FabricConfig(4, 4, 16, 16)
        small = MemoryFabric(MemoryConfig(4, 4, 3, 16, reuse=True), config).run(shape, "combined")
        large = MemoryFabric(MemoryConfig(4, 4, 3, 32, reuse=True), config).run(shape, "combined")
        self.assertEqual(large["retained_weight_waves"], 0)
        self.assertEqual(large["onchip_b_words"], 64)
        self.assertEqual(large["backing_b_words"], 32)
        self.assertEqual(small["backing_b_words"], 64)
        self.assertEqual(large["compute_cycles"], small["compute_cycles"])

    def test_double_buffer_uses_same_capacity_and_overlaps_after_preload(self):
        shape = Gemm(4, 8, 4)
        config = FabricConfig(4, 4, 32, 32)
        serial = MemoryFabric(MemoryConfig(4, 4, 3, 16), config).run(shape, "combined")
        overlap = MemoryFabric(MemoryConfig(4, 4, 3, 16, double_buffer=True),
                               config).run(shape, "combined")
        self.assertEqual(serial["a_buffer_words"], 32)
        self.assertEqual(overlap["a_buffer_words"], 32)
        self.assertEqual(overlap["a_wave_rows"], 4)
        self.assertEqual(serial["a_wave_rows"], 8)
        self.assertEqual(serial["cycles"], 77)
        self.assertEqual(overlap["cycles"], 67)
        self.assertEqual(overlap["hidden_input_cycles"], 10)
        self.assertEqual(overlap["backing_service_cycles"], serial["backing_service_cycles"])
        self.assertEqual(overlap["onchip_service_cycles"], serial["onchip_service_cycles"])

    def test_multicast_preserves_core_deliveries(self):
        shape = Gemm(4, 2, 4)
        config = FabricConfig(4, 4, 16, 16)
        shared = MemoryFabric(MemoryConfig(4, 4, 3, 16, multicast=True), config).run(shape, "split_four")
        self.assertEqual(shared["core_a_words"], 16)
        self.assertEqual(shared["core_b_words"], 16)
        self.assertEqual(shared["onchip_a_words"], 8)
        self.assertEqual(shared["onchip_b_words"], 8)
        self.assertEqual(shared["backing_a_words"], 8)
        self.assertEqual(shared["backing_b_words"], 8)
        self.assertEqual(shared["backing_output_words"], 16)

    def test_uneven_shapes_and_k_shards_conserve_work_and_words(self):
        shape = Gemm(7, 9, 7)
        config = FabricConfig(4, 6, 24, 32)
        fabric = MemoryFabric(MemoryConfig(7, 5, 3, 24), config)
        for plan in fabric.plans(shape):
            with self.subTest(plan=plan):
                result = fabric.run(shape, plan)
                core = fabric.fabric.plan_spec(shape, plan).core
                self.assertEqual(result["useful_macs"], shape.m * shape.k * shape.n)
                self.assertEqual(result["core_a_words"], shape.m * shape.k * ceildiv(shape.n, core.cols))
                self.assertEqual(result["core_b_words"], shape.n * shape.k * ceildiv(shape.m, core.wave_rows))
                self.assertEqual(result["backing_output_words"], shape.m * shape.n)
                self.assertLessEqual(result["out_buffer_words"], config.out_buffer_words)


if __name__ == "__main__":
    unittest.main()
