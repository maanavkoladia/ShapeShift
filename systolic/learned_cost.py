"""Small neural cost model for the standard 128×128 fabric configurations."""
from dataclasses import dataclass
from math import log2, sqrt
from random import Random
from statistics import fmean, pstdev

from .fabric import ceildiv
from .scheduler import geometry


GEOMETRIES = {
    "combined": (128, 128, 1, 128),
    "split_rows": (64, 128, 2, 64),
    "split_cols": (128, 64, 2, 64),
    "split_four": (64, 64, 4, 64),
}


def work_scale(shape):
    return max(1.0, shape.m * shape.k * shape.n / 16384)


def features(shape, plan, bandwidth):
    rows, cols, cores, wave_rows = GEOMETRIES[geometry(plan)]
    _, _, suffix = plan.partition("/k")
    shards = int(suffix) if suffix else 1
    m_waves = ceildiv(shape.m, wave_rows)
    n_tiles = ceildiv(shape.n, cols)
    k_tiles = ceildiv(ceildiv(shape.k, shards), rows)
    jobs = m_waves * n_tiles
    parallel_jobs = cores // shards
    job_rounds = ceildiv(jobs, parallel_jobs)
    a_words = shape.m * shape.k * n_tiles
    b_words = shape.k * shape.n * m_waves
    out_words = shape.m * shape.n
    scale = work_scale(shape)
    return (
        log2(shape.m / (wave_rows * m_waves)),
        log2(shape.k / (rows * shards * k_tiles)),
        log2(shape.n / (cols * n_tiles)),
        log2(jobs / (parallel_jobs * job_rounds)),
        log2(1 + (a_words + b_words + out_words) / (bandwidth * scale)),
        log2(1 + out_words * (shards - 1) / (128 * scale)),
        log2(1 + job_rounds / scale),
        log2(1 + k_tiles * job_rounds / scale),
        log2(rows / 64),
        log2(cols / 64),
        log2(shards),
    )


@dataclass
class CyclePredictor:
    """One hidden ReLU layer trained with stochastic gradient descent."""

    means: list
    scales: list
    hidden: list
    output: list
    intercept: float

    def inputs(self, values):
        return [(value - mean) / scale
                for value, mean, scale in zip(values, self.means, self.scales)] + [1.0]

    def activations(self, inputs):
        return [max(0.0, sum(weight * value for weight, value in zip(unit, inputs)))
                for unit in self.hidden]

    def normalized_prediction(self, activations):
        return self.intercept + sum(weight * value for weight, value in zip(self.output, activations))

    def predict(self, shape, plan, bandwidth):
        values = self.inputs(features(shape, plan, bandwidth))
        prediction = self.normalized_prediction(self.activations(values))
        return max(1, round(work_scale(shape) * 2 ** prediction))

    @classmethod
    def fit(cls, samples, *, width=16, epochs=90, seed=42):
        if not samples:
            raise ValueError("Training data must contain at least one measured plan")
        x = [features(shape, plan, bandwidth) for shape, plan, bandwidth, _ in samples]
        y = [log2(cycles / work_scale(shape)) for shape, _, _, cycles in samples]
        columns = tuple(zip(*x))
        rng = Random(seed)
        limit = sqrt(6 / (len(columns) + width))
        model = cls(
            [fmean(column) for column in columns],
            [max(pstdev(column), 0.1) for column in columns],
            [[rng.uniform(-limit, limit) for _ in range(len(columns) + 1)] for _ in range(width)],
            [rng.uniform(-limit, limit) for _ in range(width)],
            fmean(y),
        )
        training = [(model.inputs(row), target) for row, target in zip(x, y)]
        for epoch in range(epochs):
            rng.shuffle(training)
            rate = 0.004 / sqrt(1 + epoch / 15)
            for values, target in training:
                activations = model.activations(values)
                error_step = rate * (model.normalized_prediction(activations) - target)
                model.intercept -= error_step
                for unit, activation in enumerate(activations):
                    if activation > 0:
                        gradient = error_step * model.output[unit]
                        model.output[unit] -= error_step * activation
                        for index, value in enumerate(values):
                            model.hidden[unit][index] -= gradient * value
        return model
