"""Exact scheduling with geometry states and reuse across repeated layer blocks."""
from functools import lru_cache


def collapse_costs(costs):
    """Keep the cheapest local plan for each physical geometry, preserving ties."""
    cached = {}
    rows = []
    for table in costs:
        key = tuple(table.items())
        if key not in cached:
            by_mode = {}
            for plan, cycles in key:
                mode = plan.partition("/")[0]
                if mode not in by_mode or cycles < by_mode[mode][1]:
                    by_mode[mode] = (plan, cycles)
            if not by_mode:
                raise ValueError("Each GEMM must have at least one legal plan")
            cached[key] = tuple((mode, plan, cycles) for mode, (plan, cycles) in by_mode.items())
        rows.append(cached[key])
    return tuple(rows)


def block_size(rows):
    """Find the shortest block that exactly tiles the sequence."""
    prefix = [0] * len(rows)
    for index in range(1, len(rows)):
        length = prefix[index - 1]
        while length and rows[index] != rows[length]:
            length = prefix[length - 1]
        if rows[index] == rows[length]:
            length += 1
        prefix[index] = length
    period = len(rows) - prefix[-1]
    return len(rows) if len(rows) % period else period


def block_transition(rows, starting, switch_cycles):
    """Return terminal scores and backpointers from the given boundary scores."""
    current = dict(starting)
    history = []
    for row in rows:
        order = sorted(current, key=current.__getitem__)
        first = order[0]
        second = order[1] if len(order) > 1 else None
        next_scores, parents = {}, {}
        for mode, plan, cycles in row:
            # All predecessors outside this geometry pay the same switch cost.
            other = second if mode == first else first
            stay = current.get(mode)
            move = None
            if other is not None:
                move_cycles, move_changes = current[other]
                move = (move_cycles + switch_cycles, move_changes + 1)
            if stay is not None and (move is None or stay <= move):
                parent, winner = mode, stay
            else:
                parent, winner = other, move
            next_scores[mode] = (winner[0] + cycles, winner[1])
            parents[mode] = (parent, plan)
        history.append(parents)
        current = next_scores
    return current, history


def optimal_plans_fast(costs, switch_cycles, initial_mode="combined"):
    """Return an optimal plan path, minimizing cycles then physical switches."""
    rows = collapse_costs(costs)
    if not rows:
        return ()
    period = block_size(rows)
    repeats = len(rows) // period
    block = rows[:period]
    current = {initial_mode: (0, 0)}
    transitions, histories = {}, []
    for _ in range(repeats):
        # Subtract common offsets so repeated boundary states can share a solution.
        base_cycles, base_changes = min(current.values())
        boundary = tuple((mode, (cycles - base_cycles, changes - base_changes))
                         for mode, (cycles, changes) in current.items())
        if boundary not in transitions:
            transitions[boundary] = block_transition(block, boundary, switch_cycles)
        current, history = transitions[boundary]
        histories.append(history)

    mode = min(current, key=current.__getitem__)
    path = []
    for history in reversed(histories):
        for parents in reversed(history):
            mode, plan = parents[mode]
            path.append(plan)
    return tuple(reversed(path))


class PlanCache:
    """Bounded cache for schedules under one fixed, immutable cost model."""

    def __init__(self, profile, maxsize=128):
        @lru_cache(maxsize=maxsize)
        def compile_path(shapes, switch_cycles, initial_mode):
            costs = {shape: profile(shape) for shape in dict.fromkeys(shapes)}
            return optimal_plans_fast((costs[shape] for shape in shapes), switch_cycles, initial_mode)

        self._compile_path = compile_path

    def plan(self, shapes, switch_cycles, initial_mode="combined"):
        return self._compile_path(tuple(shapes), switch_cycles, initial_mode)
