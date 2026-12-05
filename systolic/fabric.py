"""Schedule disjoint output tiles and optional K shards on a partitionable fabric."""
from dataclasses import asdict, dataclass
from functools import lru_cache
from itertools import islice, product

from .model import Config, Gemm, Simulator, positive


def ceildiv(value, divisor):
    return (value + divisor - 1) // divisor


@dataclass(frozen=True)
class FabricConfig:
    rows: int = 128
    cols: int = 128
    a_buffer_words: int = 16384
    out_buffer_words: int = 16384
    io_words_per_cycle: int | None = None
    switch_cycles: int = 0
    reduction_adds_per_cycle: int = 128

    def __post_init__(self):
        for name in ("rows", "cols", "a_buffer_words", "out_buffer_words",
                     "reduction_adds_per_cycle"):
            positive(name, getattr(self, name))
        if self.rows % 2 or self.cols % 2:
            raise ValueError("Fabric dimensions must be even")
        if self.a_buffer_words < self.rows or self.out_buffer_words < self.cols:
            raise ValueError("Both buffers must fit one row of the combined mode")
        if self.io_words_per_cycle is not None:
            positive("io_words_per_cycle", self.io_words_per_cycle)
        if type(self.switch_cycles) is not int or self.switch_cycles < 0:
            raise ValueError("switch_cycles must be a nonnegative integer")


@dataclass(frozen=True)
class Plan:
    name: str
    core: Config
    cores: int
    k_shards: int


@lru_cache(maxsize=4096)
def measured_wave(rows, cols, m, k, n):
    """Memoize only shape-only single waves from the register-level simulator."""
    summary = Simulator(Config(rows, cols, m)).run(Gemm(m, k, n))["summary"]
    return tuple(summary[key] for key in
                 ("cycles", "useful_macs", "activations_in", "weights_in", "partial_outputs"))


def shard_counters(core, shape):
    """A shard holds one output tile and visits its K tiles serially."""
    full_tiles, tail = divmod(shape.k, core.rows)
    tiles = [(core.rows, full_tiles)] if full_tiles else []
    if tail:
        tiles.append((tail, 1))
    totals = [0] * 5
    for depth, count in tiles:
        wave = measured_wave(core.rows, core.cols, shape.m, depth, shape.n)
        for index, value in enumerate(wave):
            totals[index] += count * value
    return totals


class Fabric:
    def __init__(self, config=FabricConfig(), *, partition_grid=2, wave_divisor=1):
        if type(partition_grid) is not int or partition_grid not in (2, 4):
            raise ValueError("partition_grid must be 2 or 4")
        if config.rows % partition_grid or config.cols % partition_grid:
            raise ValueError("Fabric dimensions must divide evenly across the partition grid")
        positive("wave_divisor", wave_divisor)
        self.config = config
        rows, cols = config.rows, config.cols
        geometries = [
            ("combined", 1, 1), ("split_rows", 2, 1),
            ("split_cols", 1, 2), ("split_four", 2, 2),
        ]
        if partition_grid == 4:
            geometries.extend((f"grid_{r}x{c}", r, c)
                              for r in (1, 2, 4) for c in (1, 2, 4) if 4 in (r, c))
        self._plans = {}
        for name, row_groups, col_groups in geometries:
            r, c = rows // row_groups, cols // col_groups
            cores = row_groups * col_groups
            wave_rows = min(config.a_buffer_words // (cores * r),
                            config.out_buffer_words // (cores * c))
            if wave_rows == 0:
                continue
            wave_rows = max(1, wave_rows // wave_divisor)
            for shards in (1, 2, 4):
                if shards <= cores:
                    plan_name = name if shards == 1 else f"{name}/k{shards}"
                    self._plans[plan_name] = Plan(plan_name, Config(r, c, wave_rows), cores, shards)

    def plans(self, shape):
        return tuple(name for name, plan in self._plans.items() if plan.k_shards <= shape.k)

    def plan_spec(self, shape, plan):
        if plan not in self.plans(shape):
            raise ValueError(f"Plan {plan!r} is unavailable for {shape}")
        return self._plans[plan]

    def run(self, shape, plan="combined", a=None, b=None, *, multicast=False):
        """Run fixed-size rounds of output tiles, with each round ending at a barrier.

        K shards split the reduction dimension into balanced contiguous ranges.
        Output assembly uses the same shard schedule in numeric and shape-only modes.
        Multicast counts identical input requests once at the shared interface per round.
        """
        spec = self.plan_spec(shape, plan)
        if (a is None) != (b is None):
            raise ValueError("Supply both A and B, or neither")
        numeric = a is not None
        if numeric:
            for name, matrix, rows, cols in (("A", a, shape.m, shape.k),
                                              ("B", b, shape.k, shape.n)):
                if len(matrix) != rows or any(len(row) != cols for row in matrix):
                    raise ValueError(f"{name} must have shape {rows} x {cols}")
                if any(type(value) is not int for row in matrix for value in row):
                    raise ValueError(f"{name} must contain Python integers")
        output = [[0] * shape.n for _ in range(shape.m)] if numeric else None

        core = spec.core
        shard_depth, extra = divmod(shape.k, spec.k_shards)
        k_ranges = []
        k_start = 0
        for shard in range(spec.k_shards):
            depth = shard_depth + (shard < extra)
            k_ranges.append((k_start, depth))
            k_start += depth

        per_round = spec.cores // spec.k_shards
        tiles = product(range(0, shape.n, core.cols), range(0, shape.m, core.wave_rows))
        totals = dict(rounds=0, compute_cycles=0, io_cycles=0, reduction_cycles=0,
                      useful_macs=0, activations_in=0, weights_in=0, partial_outputs=0,
                      final_outputs=0, reduction_adds=0)
        simulator = Simulator(core)
        shared_input_words = 0
        while batch := tuple(islice(tiles, per_round)):
            round_cycles = round_input = round_outputs = 0
            seen_a, seen_b = set(), set()
            for n_start, m_start in batch:
                m = min(core.wave_rows, shape.m - m_start)
                n = min(core.cols, shape.n - n_start)
                round_outputs += m * n
                for start, depth in k_ranges:
                    shard_shape = Gemm(m, depth, n)
                    if numeric:
                        local_a = [row[start:start + depth] for row in a[m_start:m_start + m]]
                        local_b = [row[n_start:n_start + n] for row in b[start:start + depth]]
                        local = simulator.run(shard_shape, local_a, local_b)
                        summary = local["summary"]
                        cycles, macs, a_words, b_words, partials = (
                            summary[key] for key in
                            ("cycles", "useful_macs", "activations_in", "weights_in", "partial_outputs")
                        )
                        for row_index, row in enumerate(local["output"], m_start):
                            for col_index, value in enumerate(row, n_start):
                                output[row_index][col_index] += value
                    else:
                        cycles, macs, a_words, b_words, partials = shard_counters(core, shard_shape)
                    round_cycles = max(round_cycles, cycles)
                    if multicast:
                        # A K shard always traverses the same local K tile sequence.
                        # Deduplicate only identical operand slices in this round.
                        a_slice = (m_start, start, depth)
                        b_slice = (n_start, start, depth)
                        if a_slice not in seen_a:
                            seen_a.add(a_slice)
                            round_input += a_words
                        if b_slice not in seen_b:
                            seen_b.add(b_slice)
                            round_input += b_words
                    else:
                        round_input += a_words + b_words
                    totals["useful_macs"] += macs
                    totals["activations_in"] += a_words
                    totals["weights_in"] += b_words
                    totals["partial_outputs"] += partials
            reductions = round_outputs * (spec.k_shards - 1)
            shared_input_words += round_input
            totals["rounds"] += 1
            totals["compute_cycles"] += round_cycles
            totals["final_outputs"] += round_outputs
            totals["reduction_adds"] += reductions
            totals["reduction_cycles"] += ceildiv(reductions, self.config.reduction_adds_per_cycle)
            if self.config.io_words_per_cycle is not None:
                totals["io_cycles"] += ceildiv(round_input, self.config.io_words_per_cycle)
                totals["io_cycles"] += ceildiv(round_outputs, self.config.io_words_per_cycle)

        if totals["useful_macs"] != shape.m * shape.k * shape.n or totals["final_outputs"] != shape.m * shape.n:
            raise RuntimeError("Fabric MAC or output conservation failed")
        switch = 0 if plan == "combined" else self.config.switch_cycles
        cycles = totals["compute_cycles"] + totals["io_cycles"] + totals["reduction_cycles"] + switch
        pes = self.config.rows * self.config.cols
        summary = dict(shape=asdict(shape), plan=plan, core=asdict(core),
                       cores=spec.cores, k_shards=spec.k_shards, physical_pes=pes,
                       a_buffer_words_required=spec.cores * core.wave_rows * core.rows,
                       out_buffer_words_required=spec.cores * core.wave_rows * core.cols,
                       switch_cycles=switch, cycles=cycles, **totals)
        summary["mac_utilization"] = totals["useful_macs"] / (pes * cycles)
        if multicast:
            summary["shared_input_words"] = shared_input_words
        return dict(summary=summary, output=output)
