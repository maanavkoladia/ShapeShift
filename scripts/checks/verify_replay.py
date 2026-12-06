"""Stress memory accounting and replay cache semantics with independent cases."""
from random import Random
import unittest

from scripts.benchmarks.benchmark_replay import Catalog, Request, replay, request_layers, run_suite
from systolic import Gemm
from systolic.fabric import FabricConfig
from systolic.memory import MemoryConfig, MemoryFabric


class ReplayTests(unittest.TestCase):
    def test_mixed_decode_batches_projections_but_keeps_independent_attention(self):
        request = Request("decode", (63, 257, 1023, 2049))
        layers = {layer.name: layer.shape for layer in request_layers(request)}
        self.assertEqual(len(layers), 1584)
        self.assertEqual(layers["block1.qkv"], Gemm(4, 1024, 3072))
        self.assertEqual(layers["block1.seq1.head1.scores"], Gemm(1, 64, 63))
        self.assertEqual(layers["block1.seq4.head1.values"], Gemm(1, 2049, 64))
        self.assertEqual(request.bucketed(64), Request("decode", (64, 320, 1024, 2112)))

    def test_bucket_holds_memory_policy_and_tracks_current_mode(self):
        actual = Request("decode", (63,))
        representative = actual.bucketed(64)
        real, rounded = Gemm(1, 2, 1), Gemm(1, 3, 1)
        traces = {actual: (real,), representative: (rounded,), actual.bucketed(32): (rounded,),
                  actual.bucketed(128): (rounded,)}
        # Reuse the production scoring code on small, hand-counted profiles.
        catalog = Catalog.__new__(Catalog)

        def result(cycles):
            return dict(cycles=cycles, backing_a_words=3, backing_b_words=4,
                        backing_output_words=1, input_stall_cycles=5, output_service_cycles=2)

        catalog.measurements = {
            real: {"cold": {"combined": result(80), "split_rows": result(20)},
                   "reuse": {"combined": result(80), "split_rows": result(40)}},
            rounded: {"cold": {"combined": result(80), "split_rows": result(60)},
                      "reuse": {"combined": result(80), "split_rows": result(25)}},
        }
        catalog.best = {real: {"combined": "cold", "split_rows": "cold"},
                        rounded: {"combined": "cold", "split_rows": "reuse"}}
        stream = (actual, actual, actual)
        cache = {}
        rows = replay(catalog, stream, traces, "bucketed", cache)
        self.assertEqual([row["cycles"] for row in rows], [56, 40, 40])
        self.assertEqual([row["cache_hit"] for row in rows], [False, False, True])
        self.assertEqual([row["mode_changes"] for row in rows], [1, 0, 0])
        policies = {name: rows for name, rows, _ in run_suite(catalog, stream, traces)}
        self.assertEqual(sum(row["cycles"] for row in policies["sequence_oracle"]), 76)
        self.assertEqual(sum(row["cycles"] for row in policies["bucket_64_warm"]), 136)
        self.assertTrue(all(row["cache_hit"] for row in policies["bucket_64_warm"]))
        self.assertTrue(all(row["planning_ms"] == 0 for row in policies["fixed"]))

    def test_memory_stress_monotonicity_and_conservation(self):
        rng = Random(23)
        config = FabricConfig(4, 6, 48, 48)
        common = dict(weight_cache_words=24, reuse=True, double_buffer=True, multicast=True)
        base = MemoryFabric(MemoryConfig(5, 7, 3, **common), config)
        slower = MemoryFabric(MemoryConfig(2, 3, 11, **common), config)
        for _ in range(25):
            shape = Gemm(*(rng.randint(1, 22) for _ in range(3)))
            for plan in base.plans(shape):
                quick, slow = base.run(shape, plan), slower.run(shape, plan)
                self.assertGreaterEqual(slow["cycles"], quick["cycles"])
                for result in (quick, slow):
                    self.assertEqual(result["useful_macs"], shape.m * shape.k * shape.n)
                    self.assertEqual(result["backing_output_words"], shape.m * shape.n)
                    self.assertLessEqual(result["backing_b_words"], result["onchip_b_words"])
                    self.assertLessEqual(result["onchip_b_words"], result["core_b_words"])
                    self.assertEqual(result["backing_service_cycles"] + result["onchip_service_cycles"],
                                     result["input_stall_cycles"] + result["output_service_cycles"]
                                     + result["hidden_input_cycles"])


if __name__ == "__main__":
    unittest.main()
