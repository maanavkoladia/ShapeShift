"""Check numeric assembly, serial and parallel timing, and resource accounting."""
import unittest

from systolic import Config, Gemm, Simulator
from systolic.fabric import Fabric, FabricConfig
from systolic.mapper import ModeMapper


class FabricTests(unittest.TestCase):
    def test_all_plans_against_direct_gemm(self):
        config = FabricConfig(rows=4, cols=6, a_buffer_words=16, out_buffer_words=24)
        fabric = Fabric(config)
        for shape in (Gemm(1, 1, 1), Gemm(5, 5, 7), Gemm(9, 8, 13), Gemm(4, 6, 6)):
            a = [[(i - 2 * j) % 7 - 3 for j in range(shape.k)] for i in range(shape.m)]
            b = [[(i + j) % 5 - 2 for j in range(shape.n)] for i in range(shape.k)]
            expected = [[sum(a[i][k] * b[k][j] for k in range(shape.k))
                         for j in range(shape.n)] for i in range(shape.m)]
            baseline = Simulator(Config(4, 6, 4)).run(shape, a, b)["summary"]
            for plan in fabric.plans(shape):
                with self.subTest(shape=shape, plan=plan):
                    result = fabric.run(shape, plan, a, b)
                    self.assertEqual(result["output"], expected)
                    self.assertEqual(result["summary"], fabric.run(shape, plan)["summary"])
                    summary = result["summary"]
                    self.assertLessEqual(summary["a_buffer_words_required"], config.a_buffer_words)
                    self.assertLessEqual(summary["out_buffer_words_required"], config.out_buffer_words)
                    self.assertEqual(summary["physical_pes"], 24)
                    self.assertGreater(summary["mac_utilization"], 0)
                    self.assertLessEqual(summary["mac_utilization"], 1)
                    if plan == "combined":
                        for key in ("cycles", "useful_macs", "activations_in", "weights_in",
                                    "final_outputs", "partial_outputs", "mac_utilization"):
                            self.assertEqual(summary[key], baseline[key])

    def test_parallel_latency_and_shared_service(self):
        fabric = Fabric(FabricConfig(4, 4, 16, 16, io_words_per_cycle=10, switch_cycles=3))
        shape = Gemm(4, 2, 4)
        summary = fabric.run(shape, "split_four")["summary"]
        self.assertEqual(summary["rounds"], 1)
        self.assertEqual(summary["compute_cycles"], 6)
        self.assertEqual(summary["activations_in"], 16)
        self.assertEqual(summary["weights_in"], 16)
        self.assertEqual(summary["io_cycles"], 6)
        self.assertEqual(summary["cycles"], 15)
        self.assertEqual(summary["mac_utilization"], 32 / (16 * 15))
        combined = fabric.run(shape)["summary"]
        self.assertEqual(combined["compute_cycles"], 14)
        self.assertEqual(combined["io_cycles"], 4)
        self.assertEqual(combined["switch_cycles"], 0)

    def test_reduction_cycles_and_partial_batch(self):
        fabric = Fabric(FabricConfig(4, 4, 16, 16, reduction_adds_per_cycle=3))
        summary = fabric.run(Gemm(3, 4, 2), "split_four/k2")["summary"]
        self.assertEqual(summary["rounds"], 1)
        self.assertEqual(summary["compute_cycles"], 6)
        self.assertEqual(summary["reduction_adds"], 6)
        self.assertEqual(summary["reduction_cycles"], 2)
        self.assertEqual(summary["final_outputs"], 6)
        self.assertEqual(summary["cycles"], 8)
        partial_batch = fabric.run(Gemm(3, 2, 3), "split_cols")["summary"]
        self.assertEqual(partial_batch["rounds"], 2)
        self.assertEqual(partial_batch["compute_cycles"], 19)

    def test_unavailable_plans_and_bad_inputs(self):
        fabric = Fabric(FabricConfig(4, 4, 4, 4))
        self.assertEqual(fabric.plans(Gemm(2, 2, 2)), ("combined",))
        fabric = Fabric(FabricConfig(4, 4, 16, 16))
        shape = Gemm(1, 1, 1)
        with self.assertRaises(ValueError):
            fabric.run(shape, "split_four/k2")
        with self.assertRaises(ValueError):
            fabric.run(shape, a=[[1]])
        with self.assertRaises(ValueError):
            fabric.run(shape, a=[[1]], b=[[1, 2]])
        with self.assertRaises(ValueError):
            fabric.run(shape, a=[[True]], b=[[1]])
        with self.assertRaises(ValueError):
            FabricConfig(5, 4, 16, 16)
        with self.assertRaises(ValueError):
            FabricConfig(io_words_per_cycle=0)

    def test_mapper_uses_calibration_and_legal_plans(self):
        cfg = FabricConfig()
        samples = [
            (Gemm(128, 64, 128), {"combined": 100, "split_four": 60}),
            (Gemm(256, 64, 64), {"combined": 110, "split_four": 85}),
            (Gemm(512, 128, 64), {"combined": 120, "split_four": 115}),
        ]
        mapper = ModeMapper(cfg, samples)
        shape = Gemm(256, 64, 128)
        self.assertEqual(mapper.select(shape, ("combined", "split_four")), "split_four")
        self.assertEqual(mapper.select(shape, ("combined", "split_cols")), "combined")
        self.assertEqual(mapper.select(shape, ("combined",)), "combined")


if __name__ == "__main__":
    unittest.main(verbosity=2)
