"""Explicit clocked PE registers; see docs/architecture.md for the contract."""
from dataclasses import asdict, dataclass
from math import isfinite


def positive(name, value):
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer")


@dataclass(frozen=True)
class Config:
    rows: int = 64
    cols: int = 64
    wave_rows: int = 128
    clock_mhz: float | None = None

    def __post_init__(self):
        for name in ("rows", "cols", "wave_rows"):
            positive(name, getattr(self, name))
        if self.clock_mhz is not None:
            if not isfinite(self.clock_mhz) or self.clock_mhz <= 0:
                raise ValueError("clock_mhz must be finite and positive")


@dataclass(frozen=True)
class Gemm:
    m: int
    k: int
    n: int

    def __post_init__(self):
        for name in ("m", "k", "n"):
            positive(name, getattr(self, name))


class Simulator:
    def __init__(self, config=Config()):
        self.config = config

    def run(self, shape, a=None, b=None, on_cycle=None, detailed_trace=False):
        """Run/reset a GEMM. Optional A and B must be rectangular Python int lists.

        With no values supplied, identical valid tokens propagate with dummy zero
        payloads. on_cycle(record) receives each clock; traces are not retained.
        Result includes summary, per-PE counts, and optional numeric output.
        """
        numeric = a is not None and b is not None
        if (a is None) != (b is None):
            raise ValueError("Supply both A and B, or neither")
        if numeric:
            for name, matrix, nr, nc in (("A", a, shape.m, shape.k),
                                          ("B", b, shape.k, shape.n)):
                if len(matrix) != nr or any(len(row) != nc for row in matrix):
                    raise ValueError(f"{name} must have shape {nr} x {nc}")
                if any(type(v) is not int for row in matrix for v in row):
                    raise ValueError(f"{name} must contain Python integers")
        rows, cols = self.config.rows, self.config.cols
        counts = [[0] * cols for _ in range(rows)]
        output = [[0] * shape.n for _ in range(shape.m)] if numeric else None
        totals = dict(cycles=0, preload_cycles=0, execution_cycles=0, waves=0,
                      useful_macs=0, weights_in=0, activations_in=0,
                      partial_outputs=0, final_outputs=0)

        def emit(phase, local_cycle, cmacs=0, wi=0, ai=0, po=0, fo=0, active=None):
            if on_cycle is not None:
                on_cycle(dict(cycle=totals["cycles"], phase=phase,
                              wave=totals["waves"], m_start=m0, k_start=k0,
                              n_start=n0, local_cycle=local_cycle,
                              useful_macs=cmacs, weights_in=wi, activations_in=ai,
                              partial_outputs=po, final_outputs=fo, active_pes=active))
            totals["cycles"] += 1
            totals["preload_cycles" if phase == "preload" else "execution_cycles"] += 1
            for key, value in (("useful_macs", cmacs), ("weights_in", wi),
                               ("activations_in", ai), ("partial_outputs", po),
                               ("final_outputs", fo)):
                totals[key] += value

        # Finite M-wave buffering; reload B per wave, no inter-wave overlap.
        for n0 in range(0, shape.n, cols):
            nt = min(cols, shape.n - n0)
            for m0 in range(0, shape.m, self.config.wave_rows):
                mt = min(self.config.wave_rows, shape.m - m0)
                for k0 in range(0, shape.k, rows):
                    kt = min(rows, shape.k - k0)
                    weights = [[0] * cols for _ in range(rows)]
                    # Top-injected reversed padded rows reach their target PEs
                    # after exactly rows clocks; each shift is a physical hop.
                    for t in range(rows):
                        sr = rows - 1 - t
                        incoming = [b[k0 + sr][n0 + c]
                                    if numeric and sr < kt and c < nt else 0
                                    for c in range(cols)]
                        weights = [incoming] + weights[:-1]
                        emit("preload", t, wi=nt if sr < kt else 0,
                             active=[] if detailed_trace else None)

                    # Tokens are (M-row tag, integer payload), None is a bubble.
                    act = [[None] * cols for _ in range(rows)]
                    ps = [[None] * cols for _ in range(rows)]
                    received = set()
                    t = 0
                    while len(received) < mt * nt:
                        next_act = [[None] * cols for _ in range(rows)]
                        next_ps = [[None] * cols for _ in range(rows)]
                        active = [] if detailed_trace else None
                        cmacs = ai = po = fo = 0
                        for r in range(rows):
                            for c in range(nt):
                                mi = t - r
                                if c == 0:
                                    x = ((mi, a[m0 + mi][k0 + r] if numeric else 0)
                                         if r < kt and 0 <= mi < mt else None)
                                    ai += int(x is not None)
                                else:
                                    x = act[r][c - 1]
                                # Column-skewed zero sums meet row-skewed inputs.
                                top_m = t - c
                                p = (((top_m, 0) if 0 <= top_m < mt else None)
                                     if r == 0 else ps[r - 1][c])
                                next_act[r][c] = x
                                if r < kt:
                                    if (x is None) != (p is None):
                                        raise RuntimeError("Activation/psum validity mismatch")
                                    if x is not None:
                                        if x[0] != p[0]:
                                            raise RuntimeError("Activation/psum tag mismatch")
                                        p = (p[0], p[1] + x[1] * weights[r][c])
                                        cmacs += 1
                                        counts[r][c] += 1
                                        if active is not None:
                                            active.append((r, c))
                                # Padded physical rows forward partial sums.
                                next_ps[r][c] = p
                                if r == rows - 1 and p is not None:
                                    key = (p[0], c)
                                    if key in received:
                                        raise RuntimeError("Duplicate wave output")
                                    received.add(key)
                                    po += 1
                                    if output is not None:
                                        output[m0 + p[0]][n0 + c] += p[1]
                                    if k0 + kt == shape.k:
                                        fo += 1
                        # All inter-PE reads above use OLD registers only.
                        act, ps = next_act, next_ps
                        emit("execute", t, cmacs=cmacs, ai=ai, po=po, fo=fo, active=active)
                        t += 1
                        # Liveness guard only; receiving outputs determines completion.
                        if t > mt + rows + cols:
                            raise RuntimeError("Wave failed to drain")
                    totals["waves"] += 1
        if totals["useful_macs"] != shape.m * shape.k * shape.n:
            raise RuntimeError("Useful MAC conservation failed")
        if totals["final_outputs"] != shape.m * shape.n:
            raise RuntimeError("Final output conservation failed")
        capacity = rows * cols
        summary = dict(shape=asdict(shape), config=asdict(self.config),
                       dataflow="stationary_rhs", **totals)
        summary.update(
            mac_utilization=totals["useful_macs"] / (capacity * totals["cycles"]),
            execution_mac_utilization=totals["useful_macs"] / (capacity * totals["execution_cycles"]),
            latency_seconds=None if self.config.clock_mhz is None else
                totals["cycles"] / (self.config.clock_mhz * 1e6))
        return dict(summary=summary, pe_mac_counts=counts, output=output)
