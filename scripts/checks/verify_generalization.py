"""Validate independent workload shapes and equal-budget profiling."""
import json
import unittest

from scripts import REPO_ROOT
from scripts.benchmarks.benchmark_generalization import candidates, decoder_layers, timed_profiles, vgg16_layers
from systolic import Gemm
from systolic.fabric import Fabric, FabricConfig
from systolic.learned_cost import CyclePredictor
from systolic.scheduler import Layer


class GeneralizationTests(unittest.TestCase):
    def test_vgg16_trace(self):
        layers = tuple(vgg16_layers())
        self.assertEqual(len(layers), 16)
        self.assertEqual(layers[0].shape, Gemm(50176, 27, 64))
        self.assertEqual(layers[-3].shape, Gemm(1, 25088, 4096))
        self.assertEqual(sum(layer.shape.m * layer.shape.k * layer.shape.n
                             for layer in layers), 15_470_264_320)

    def test_new_decoder_shapes(self):
        prefill = tuple(decoder_layers(256))
        decode = tuple(decoder_layers(1))
        self.assertEqual(len(prefill), 432)
        self.assertEqual(len(decode), 432)
        self.assertEqual(prefill[0].shape, Gemm(256, 1024, 3072))
        self.assertEqual(decode[0].shape, Gemm(1, 1024, 3072))
        self.assertEqual(decode[1].shape, Gemm(1, 64, 256))

    def test_matched_shortlists_and_exact_profile(self):
        root = REPO_ROOT
        model = CyclePredictor(**json.loads((root / "results/cnn_mapping/cycle_predictor.json").read_text()))
        shape = Gemm(3, 2, 2)
        layers = (Layer("test", shape),)
        fabric = Fabric(FabricConfig(io_words_per_cycle=128))
        legal = fabric.plans(shape)
        predicted, learned, heuristic = candidates(shape, legal, model, 128)
        self.assertEqual(tuple(predicted), legal)
        self.assertEqual(len(learned), len(heuristic))
        self.assertIn("combined", learned)
        self.assertIn("combined", heuristic)
        self.assertTrue(set(heuristic).issubset(legal))
        self.assertTrue(set(learned).issubset(legal))
        scored, _ = timed_profiles(layers, {shape: heuristic}, 128)
        for plan in heuristic:
            self.assertEqual(scored[shape][plan], fabric.run(shape, plan)["summary"]["cycles"])


if __name__ == "__main__":
    unittest.main()
