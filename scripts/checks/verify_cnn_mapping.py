"""Verify the CNN trace and learned-mapping experiment invariants."""
import unittest

from scripts import REPO_ROOT
from scripts.benchmarks.benchmark_learned import execution_cost, shortlist, training_data
from systolic import Gemm
from systolic.cnn import resnet50_layers
from systolic.learned_cost import CyclePredictor


class CnnMappingTests(unittest.TestCase):
    def test_resnet_trace_shape_and_order(self):
        batch1 = tuple(resnet50_layers(1))
        batch8 = tuple(resnet50_layers(8))
        self.assertEqual(len(batch1), 54)
        self.assertEqual(sum(layer.shape.m * layer.shape.k * layer.shape.n
                             for layer in batch1), 4_089_184_256)
        by_name = {layer.name: layer.shape for layer in batch1}
        self.assertEqual(by_name["conv1"], Gemm(12544, 147, 64))
        self.assertEqual(by_name["layer2.0.conv1"], Gemm(3136, 256, 128))
        self.assertEqual(by_name["layer2.0.conv2"], Gemm(784, 1152, 128))
        self.assertEqual(by_name["layer2.0.downsample.0"], Gemm(784, 256, 512))
        self.assertEqual(by_name["fc"], Gemm(1, 2048, 1000))
        for single, batched in zip(batch1, batch8, strict=True):
            self.assertEqual(single.name, batched.name)
            self.assertEqual(batched.shape, Gemm(8 * single.shape.m, single.shape.k, single.shape.n))

    def test_predictor_learns_per_plan_costs(self):
        shape = Gemm(256, 64, 128)
        samples = [(shape, "combined", 128, 1532), (shape, "split_four", 128, 1276),
                   (shape, "combined", 32, 3068), (shape, "split_four", 32, 2860)]
        model = CyclePredictor.fit(samples, epochs=400)
        for shape, plan, bandwidth, cycles in samples:
            self.assertLess(abs(model.predict(shape, plan, bandwidth) / cycles - 1), 0.15)
        self.assertEqual(model, CyclePredictor.fit(samples, epochs=400))

    def test_held_out_shapes_and_shortlist(self):
        held_out = {layer.shape for batch in (1, 8) for layer in resnet50_layers(batch)}
        training, _ = training_data(REPO_ROOT, held_out)
        self.assertTrue(training)
        self.assertFalse({row[0] for row in training} & held_out)
        options = {"combined": 100, "split_rows": 90, "split_four": 80}
        self.assertEqual(shortlist(options), tuple(options))
        self.assertEqual(shortlist(options, top=1), ("combined", "split_four"))
        self.assertEqual(execution_cost(("split_four", "split_four/k2"), [
            {"split_four": 80}, {"split_four/k2": 50}], 16), (146, 1))


if __name__ == "__main__":
    unittest.main()
