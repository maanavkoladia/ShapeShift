"""Offline scheduling for an ordered sequence of GEMMs."""
from dataclasses import asdict, dataclass, replace

from .fast_scheduler import optimal_plans_fast
from .fabric import Fabric
from .model import Gemm, positive


POLICIES = ("fixed", "always_split", "greedy", "optimal")


@dataclass(frozen=True)
class Layer:
    name: str
    shape: Gemm


def geometry(plan):
    return plan.partition("/")[0]


def optimal_plans(costs, switch_cycles, initial_mode="combined"):
    """Minimize cycles, breaking ties by the number of physical mode changes."""
    best = {initial_mode: (0, 0)}
    predecessors = []
    for layer in costs:
        next_best, previous = {}, {}
        for plan, run_cycles in layer.items():
            def score(parent):
                cycles, changes = best[parent]
                changed = geometry(parent) != geometry(plan)
                return cycles + run_cycles + changed * switch_cycles, changes + changed

            parent = min(best, key=score)
            next_best[plan] = score(parent)
            previous[plan] = parent
        best = next_best
        predecessors.append(previous)

    plan = min(best, key=best.__getitem__)
    path = []
    for previous in reversed(predecessors):
        path.append(plan)
        plan = previous[plan]
    return tuple(reversed(path))


def greedy_plans(costs, switch_cycles, initial_mode="combined"):
    path = []
    current = initial_mode
    for layer in costs:
        plan = min(layer, key=lambda candidate: (
            layer[candidate] + (geometry(candidate) != geometry(current)) * switch_cycles,
            geometry(candidate) != geometry(current),
        ))
        path.append(plan)
        current = plan
    return tuple(path)


class SequenceScheduler:
    """Profile each distinct GEMM once, then reuse the costs for any switch latency."""

    def __init__(self, fabric, *, multicast=False):
        self.switch_cycles = fabric.config.switch_cycles
        self.fabric = Fabric(replace(fabric.config, switch_cycles=0))
        self.multicast = multicast
        self.profiles = {}

    def profile(self, shape):
        if shape not in self.profiles:
            self.profiles[shape] = {
                plan: self.fabric.run(shape, plan, multicast=self.multicast)["summary"]["cycles"]
                for plan in self.fabric.plans(shape)
            }
        return self.profiles[shape].copy()

    def schedule(self, layers, policy="optimal", *, switch_cycles=None, initial_mode="combined"):
        layers = tuple(layers)
        if not layers:
            raise ValueError("A schedule needs at least one GEMM")
        if policy not in POLICIES:
            raise ValueError(f"Unknown scheduling policy {policy!r}")
        if initial_mode not in self.fabric.plans(Gemm(1, 1, 1)):
            raise ValueError(f"Initial mode {initial_mode!r} is unavailable")
        if switch_cycles is None:
            switch_cycles = self.switch_cycles
        if type(switch_cycles) is not int or switch_cycles < 0:
            raise ValueError("switch_cycles must be a nonnegative integer")
        costs = tuple(self.profile(layer.shape) for layer in layers)
        if policy == "optimal":
            path = optimal_plans_fast(costs, switch_cycles, initial_mode)
        elif policy == "greedy":
            path = greedy_plans(costs, switch_cycles, initial_mode)
        else:
            fixed_plan = {"fixed": "combined", "always_split": "split_four"}[policy]
            if fixed_plan not in costs[0]:
                raise ValueError(f"Policy {policy!r} requires the {fixed_plan!r} mode")
            path = (fixed_plan,) * len(layers)

        steps = []
        elapsed = changes = useful_macs = 0
        current = initial_mode
        for layer, plan, options in zip(layers, path, costs):
            changed = geometry(plan) != geometry(current)
            transition = switch_cycles if changed else 0
            cycles = options[plan]
            elapsed += cycles + transition
            changes += changed
            useful_macs += layer.shape.m * layer.shape.k * layer.shape.n
            steps.append(dict(layer=layer.name, shape=asdict(layer.shape), plan=plan,
                              run_cycles=cycles, mode_changed=changed,
                              switch_cycles=transition, finish_cycle=elapsed))
            current = plan
        return dict(policy=policy, initial_mode=initial_mode, final_mode=geometry(current),
                    layers=len(layers), distinct_shapes=len({layer.shape for layer in layers}),
                    cycles=elapsed, run_cycles=sum(step["run_cycles"] for step in steps),
                    switch_cycles=changes * switch_cycles, mode_changes=changes,
                    useful_macs=useful_macs, steps=steps)


def transformer_layers(tokens, context, *, blocks=12, hidden=768, heads=12, feed_forward=3072):
    """Illustrative decoder GEMMs, with fused QKV and serial attention heads."""
    for name, value in (("tokens", tokens), ("context", context), ("blocks", blocks),
                        ("hidden", hidden), ("heads", heads), ("feed_forward", feed_forward)):
        positive(name, value)
    if context < tokens or hidden % heads:
        raise ValueError("Context must cover the input tokens and heads must divide hidden size")
    head_dim = hidden // heads
    for block in range(1, blocks + 1):
        prefix = f"block{block}"
        yield Layer(f"{prefix}.qkv", Gemm(tokens, hidden, 3 * hidden))
        for head in range(1, heads + 1):
            yield Layer(f"{prefix}.head{head}.scores", Gemm(tokens, head_dim, context))
            yield Layer(f"{prefix}.head{head}.values", Gemm(tokens, context, head_dim))
        yield Layer(f"{prefix}.attention_output", Gemm(tokens, hidden, hidden))
        yield Layer(f"{prefix}.ff_up", Gemm(tokens, hidden, feed_forward))
        yield Layer(f"{prefix}.ff_down", Gemm(tokens, feed_forward, hidden))
