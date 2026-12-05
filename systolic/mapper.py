"""Select a plan using measurements from a separate calibration workload."""
from math import dist, log, log2


def features(shape, config):
    wave = min(config.a_buffer_words // config.rows, config.out_buffer_words // config.cols)
    dims = (shape.m, shape.k, shape.n)
    scales = (wave, config.rows, config.cols)
    sizes = tuple(log2(size / scale) for size, scale in zip(dims, scales))
    tails = tuple(((size - 1) % scale + 1) / scale for size, scale in zip(dims, scales))
    return sizes + tails


class ModeMapper:
    """Rank legal plans by relative completion time on up to three nearby GEMMs."""

    def __init__(self, config, calibration):
        self.config = config
        self.samples = []
        for shape, cycles in calibration:
            baseline = cycles["combined"]
            scores = {plan: log(value / baseline) for plan, value in cycles.items()}
            self.samples.append((features(shape, config), scores))

    def select(self, shape, plans):
        target = features(shape, self.config)
        legal = set(plans)
        neighbors = sorted(
            ((dist(target, point), index, scores)
             for index, (point, scores) in enumerate(self.samples)
             if legal.issubset(scores)),
        )[:3]
        if not neighbors:
            return "combined"
        return min(plans, key=lambda plan: sum(scores[plan] for _, _, scores in neighbors))
