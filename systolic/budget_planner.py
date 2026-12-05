"""Cache-first scheduling with explicit amortization gates for expensive planning.

Budgets are measured deployment inputs. Predictions are not guarantees. The
profile callback must include every legal plan and use the same cost contract.
"""
from collections import OrderedDict
from dataclasses import dataclass, field

from .fast_scheduler import optimal_plans_fast


@dataclass(frozen=True)
class PreparedRequest:
    """Immutable request signature hashed once when model dimensions are known.

    Include preparation in cold setup. Reuse this object on the request path;
    rehashing hundreds of layer shapes can exceed small execution savings.
    """
    shapes: tuple
    _hash: int = field(init=False,repr=False,compare=False)
    unique: tuple = field(init=False,repr=False,compare=False)

    def __post_init__(self):
        object.__setattr__(self,"shapes",tuple(self.shapes))
        object.__setattr__(self,"_hash",hash(self.shapes))
        object.__setattr__(self,"unique",tuple(dict.fromkeys(self.shapes)))

    def __hash__(self):
        return self._hash


def quick_path(shapes,tables,switch=16,initial="combined"):
    """Switch-aware greedy path, memoizing repeated (shape, incoming mode)."""
    return quick_schedule(shapes,tables,switch,initial)[0]


def quick_schedule(shapes,tables,switch=16,initial="combined"):
    """Return a greedy path, its estimate, and fixed estimate in one traversal."""
    choices={}
    path=[]
    total=0
    fixed=switch*(initial!='combined') if shapes else 0
    for shape in shapes:
        key=shape,initial
        choice=choices.get(key)
        if choice is None:
            table=tables[shape]
            plan=min(table,key=lambda p:table[p]+switch*(p.partition('/')[0]!=initial))
            choice=(plan,table[plan]+switch*(plan.partition('/')[0]!=initial),table['combined'])
            choices[key]=choice
        plan,step,fixed_step=choice
        total+=step
        fixed+=fixed_step
        path.append(plan)
        initial=plan.partition('/')[0]
    return tuple(path),total,fixed


def path_cycles(shapes, tables, path, switch=16, initial="combined"):
    total = 0
    for shape, plan in zip(shapes, path, strict=True):
        mode = plan.partition("/")[0]
        total += tables[shape][plan] + switch*(mode != initial)
        initial = mode
    return total


class BudgetPlanner:
    def __init__(self, heuristic, neural, profile, *, neural_ms, profile_ms,
                 clock_mhz=1000, maxsize=128, uncertainty=0.05):
        if min(neural_ms, profile_ms) < 0 or clock_mhz <= 0 or maxsize <= 0:
            raise ValueError("Invalid planning budget")
        if not 0 <= uncertainty <= 1:
            raise ValueError("Invalid uncertainty allowance")
        self.heuristic, self.neural, self.profile = heuristic, neural, profile
        self.neural_ms, self.profile_ms = neural_ms, profile_ms
        self.clock_mhz, self.maxsize, self.uncertainty = clock_mhz, maxsize, uncertainty
        self.cache = OrderedDict()

    def plan(self, shapes, *, expected_uses=1, switch=16, initial="combined"):
        if expected_uses < 1:
            raise ValueError("Expected uses must be positive")
        request = shapes if isinstance(shapes,PreparedRequest) else PreparedRequest(tuple(shapes))
        shapes = request.shapes
        # Each instance binds one immutable hardware/predictor contract.
        # Reuse expectations are included to avoid locking a long-lived request
        # to a plan compiled under a one-use budget.
        key = request, expected_uses, switch, initial
        cached = self.cache.get(key)
        if cached is not None:
            self.cache.move_to_end(key)
            return cached[0], "cache", False
        table = {s: self.heuristic(s) for s in request.unique}
        path, estimate, fixed = quick_schedule(shapes,table,switch,initial)
        # This is an explicit heuristic allowance for potential remaining regret,
        # not a proven bound or access to the target's measured oracle.
        opportunity_ms = min(max(0, fixed-estimate), self.uncertainty*estimate)
        opportunity_ms *= expected_uses / (self.clock_mhz*1000)
        decision, profiled = "heuristic", False
        if opportunity_ms > self.profile_ms:
            table = self.profile(request.unique)
            decision, profiled = "profile", True
        elif opportunity_ms > self.neural_ms:
            table = {s: self.neural(s) for s in request.unique}
            decision = "neural"
        if decision != "heuristic":
            path = optimal_plans_fast([table[s] for s in shapes], switch, initial)
        self.cache[key] = path, decision
        if len(self.cache) > self.maxsize:
            self.cache.popitem(last=False)
        return path, decision, profiled
