"""Two-interface memory timing around measured systolic array waves."""
from collections import OrderedDict
from dataclasses import dataclass, replace
from itertools import islice, product

from .fabric import Fabric, FabricConfig, ceildiv, measured_wave
from .model import positive


@dataclass(frozen=True)
class MemoryConfig:
    backing_words_per_cycle: int
    onchip_words_per_cycle: int
    backing_latency: int = 32
    weight_cache_words: int = 16384
    reuse: bool = False
    double_buffer: bool = False
    multicast: bool = False

    def __post_init__(self):
        positive("backing_words_per_cycle", self.backing_words_per_cycle)
        positive("onchip_words_per_cycle", self.onchip_words_per_cycle)
        for name in ("backing_latency", "weight_cache_words"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 0:
                raise ValueError(f"{name} must be a nonnegative integer")


class WeightCache:
    """Word-bounded LRU of exact B slices, flushed at each GEMM boundary."""

    def __init__(self, capacity):
        self.capacity = capacity
        self.words = 0
        self.tiles = OrderedDict()

    def fetch(self, key, words):
        if key in self.tiles:
            self.tiles.move_to_end(key)
            return 0
        if words <= self.capacity:
            while self.words + words > self.capacity:
                _, removed = self.tiles.popitem(last=False)
                self.words -= removed
            self.tiles[key] = words
            self.words += words
        return words


class MemoryFabric:
    def __init__(self, memory, fabric=FabricConfig(), *, partition_grid=2, wave_divisor=1):
        self.memory = memory
        self.fabric_config = fabric
        banks = 2 if memory.double_buffer else 1
        self.fabric = Fabric(replace(fabric, a_buffer_words=fabric.a_buffer_words // banks),
                             partition_grid=partition_grid, wave_divisor=wave_divisor)
        self.a_banks = banks

    def plans(self, shape):
        return self.fabric.plans(shape)

    def backing_cycles(self, words):
        if words == 0:
            return 0
        return self.memory.backing_latency + ceildiv(words, self.memory.backing_words_per_cycle)

    def run(self, shape, plan):
        """Profile one GEMM, including shared service, reduction, and final writes."""
        spec = self.fabric.plan_spec(shape, plan)
        core = spec.core
        memory = self.memory
        shard_depth, extra = divmod(shape.k, spec.k_shards)
        ranges = []
        start = 0
        for shard in range(spec.k_shards):
            depth = shard_depth + (shard < extra)
            ranges.append((start, depth))
            start += depth
        slots = spec.cores // spec.k_shards
        tiles = product(range(0, shape.n, core.cols), range(0, shape.m, core.wave_rows))
        resident = [None] * spec.cores
        cache = WeightCache(memory.weight_cache_words if memory.reuse else 0)
        totals = dict(cycles=0, compute_cycles=0, input_stall_cycles=0, output_service_cycles=0,
                      hidden_input_cycles=0, reduction_cycles=0, backing_service_cycles=0,
                      onchip_service_cycles=0, backing_a_words=0, backing_b_words=0,
                      backing_output_words=0, onchip_a_words=0, onchip_b_words=0,
                      onchip_output_words=0, core_a_words=0, core_b_words=0,
                      useful_macs=0, rounds=0, wave_steps=0, retained_weight_waves=0,
                      avoided_preload_core_cycles=0)
        while batch := tuple(islice(tiles, slots)):
            batch = [(n0, m0, min(core.cols, shape.n - n0), min(core.wave_rows, shape.m - m0))
                     for n0, m0 in batch]
            finish = prefetch_open = totals["cycles"]
            for offset in range(0, ranges[0][1], core.rows):
                stage_a = stage_b = backing_b = 0
                compute = preload = 0
                seen_a, seen_b = set(), set()
                for slot, (n0, m0, n, m) in enumerate(batch):
                    for shard, (k0, count) in enumerate(ranges):
                        if offset >= count:
                            continue
                        k = min(core.rows, count - offset)
                        a_key = (m0, k0 + offset, m, k)
                        b_key = (n0, k0 + offset, n, k)
                        core_index = slot * spec.k_shards + shard
                        reuse = memory.reuse and resident[core_index] == b_key
                        wave_cycles, macs, a_words, b_words, _ = measured_wave(core.rows, core.cols, m, k, n)
                        totals["useful_macs"] += macs
                        totals["core_a_words"] += a_words
                        if not memory.multicast or a_key not in seen_a:
                            stage_a += a_words
                            seen_a.add(a_key)
                        if reuse:
                            compute = max(compute, wave_cycles - core.rows)
                            totals["retained_weight_waves"] += 1
                            totals["avoided_preload_core_cycles"] += core.rows
                            continue
                        compute = max(compute, wave_cycles)
                        preload = core.rows
                        resident[core_index] = b_key
                        totals["core_b_words"] += b_words
                        if not memory.multicast or b_key not in seen_b:
                            stage_b += b_words
                            backing_b += cache.fetch(b_key, b_words)
                            seen_b.add(b_key)

                # The B staging bank is free once the current weight preload ends.
                # A second bank can fill during execution of the preceding K step.
                if stage_b > self.fabric_config.rows * self.fabric_config.cols:
                    raise RuntimeError("Weight staging capacity exceeded")
                backing = self.backing_cycles(stage_a + backing_b)
                onchip = ceildiv(stage_a + stage_b, memory.onchip_words_per_cycle)
                input_service = backing + onchip
                stage_start = prefetch_open if memory.double_buffer else finish
                compute_start = max(finish, stage_start + input_service)
                stall = compute_start - finish
                finish = compute_start + compute
                prefetch_open = compute_start + preload
                totals["wave_steps"] += 1
                totals["compute_cycles"] += compute
                totals["input_stall_cycles"] += stall
                totals["hidden_input_cycles"] += input_service - stall
                totals["backing_service_cycles"] += backing
                totals["onchip_service_cycles"] += onchip
                totals["backing_a_words"] += stage_a
                totals["backing_b_words"] += backing_b
                totals["onchip_a_words"] += stage_a
                totals["onchip_b_words"] += stage_b

            outputs = sum(n * m for _, _, n, m in batch)
            reduction = ceildiv(outputs * (spec.k_shards - 1), self.fabric_config.reduction_adds_per_cycle)
            output_backing = self.backing_cycles(outputs)
            output_onchip = ceildiv(outputs, memory.onchip_words_per_cycle)
            totals["cycles"] = finish + reduction + output_backing + output_onchip
            totals["rounds"] += 1
            totals["reduction_cycles"] += reduction
            totals["output_service_cycles"] += output_backing + output_onchip
            totals["backing_service_cycles"] += output_backing
            totals["onchip_service_cycles"] += output_onchip
            totals["backing_output_words"] += outputs
            totals["onchip_output_words"] += outputs

        if (totals["useful_macs"] != shape.m * shape.k * shape.n
                or totals["backing_output_words"] != shape.m * shape.n):
            raise RuntimeError("Work or output conservation failed")
        if totals["cycles"] != sum(totals[key] for key in ("compute_cycles", "input_stall_cycles",
                                                          "output_service_cycles", "reduction_cycles")):
            raise RuntimeError("Memory timing does not balance")
        return dict(**totals, a_wave_rows=core.wave_rows, physical_pes=self.fabric_config.rows *
                    self.fabric_config.cols, a_buffer_words=self.a_banks * spec.cores * core.rows *
                    core.wave_rows, out_buffer_words=spec.cores * core.cols * core.wave_rows,
                    weight_staging_words=self.fabric_config.rows * self.fabric_config.cols,
                    weight_cache_words=memory.weight_cache_words)
