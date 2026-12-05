"""Independent timing model of the 64-PE prototype's load/compute/result contract.

This is an analytical estimator, not RTL or the golden register simulator.
Multicast uses operand identity, never coincidentally equal numeric values.
Optional accumulation and prefetch are proposed hardware, not measured RTL.
"""
from dataclasses import dataclass
from functools import lru_cache
from itertools import permutations
from math import ceil


# R, C, single-bank M capacity, physical (row, column, A edge, B edge).
GEOMETRIES = {
    "combined": (8, 8, 16, ((0, 0, 0, 0),)),
    "split_rows": (4, 8, 16, ((0, 0, 0, 0), (4, 0, 0, 1))),
    "split_cols": (8, 4, 8, ((0, 0, 0, 0), (0, 4, 1, 0))),
    "split_four": (4, 4, 8, ((0, 0, 0, 0), (0, 4, 1, 0),
                               (4, 0, 0, 1), (4, 4, 1, 1))),
}


@dataclass(frozen=True)
class Options:
    operand_rate: float = 2
    result_rate: int = 8
    multicast: bool = True
    accumulate: bool = False
    double_buffer: bool = False
    accumulator_rate: int = 16
    accumulator_latency: int = 0
    stream_final: bool = False

    def __post_init__(self):
        if self.operand_rate not in (0.5, 1, 2, 4, 8, 16):
            raise ValueError("Unsupported operand link rate")
        if self.result_rate <= 0 or self.accumulator_rate <= 0 or self.accumulator_latency < 0:
            raise ValueError("Invalid result/accumulator service")
        if self.stream_final and not self.accumulate:
            raise ValueError("Final-sum forwarding requires accumulation")


def chunks(size, count):
    base, extra = divmod(size, count)
    start, result = 0, []
    for index in range(count):
        length = base + (index < extra)
        result.append((start, length))
        start += length
    return result


@lru_cache(maxsize=16384)
def input_words(tiles, mode, k0, k, multicast):
    """Count source words with the prototype's physical multicast restrictions."""
    edges = GEOMETRIES[mode][3]
    words = {}
    delivered = 0
    for q, m0, m, n0, n in tiles:
        r0, c0, ae, be = edges[q]
        for kk in range(k):
            for i in range(m):
                words.setdefault((0, r0 + kk, i), {})[ae] = (m0 + i, k0 + kk)
                delivered += 1
            for j in range(n):
                words.setdefault((1, c0 + j, kk), {})[be] = (k0 + kk, n0 + j)
                delivered += 1
    source = 0
    for (port, _, addr), values in words.items():
        shared = (multicast and len(values) == 2 and values[0] == values[1]
                  and addr < (8 if port == 0 else 4))
        source += 1 if shared else len(values)
    return source, delivered


@lru_cache(maxsize=4096)
def rounds(shape, mode, mapping="balanced", double_buffer=False):
    """Choose output tiling and a deterministic placement using source identities."""
    M, _, N = shape
    R, C, maxm, edges = GEOMETRIES[mode]
    maxm //= 2 if double_buffer else 1  # same 128 A words, split across banks
    rs, cs = mode in ("split_rows", "split_four"), mode in ("split_cols", "split_four")
    if mapping == "python":
        tiles = [(m0, min(maxm, M-m0), n0, min(C, N-n0))
                 for n0 in range(0, N, C) for m0 in range(0, M, maxm)]
        groups = [tiles[i:i+len(edges)] for i in range(0, len(tiles), len(edges))]
    elif mapping == "balanced":
        mc, nc = ceil(M/maxm), ceil(N/C)
        mc += bool(rs and mc % 2 and mc < M)
        nc += bool(cs and nc % 2 and nc < N)
        mr, nr = chunks(M, mc), chunks(N, nc)
        ms, ns = 2 if rs else 1, 2 if cs else 1
        groups = [[(m0, m, n0, n) for m0, m in mr[i:i+ms] for n0, n in nr[j:j+ns]]
                  for i in range(0, mc, ms) for j in range(0, nc, ns)]
    else:
        raise ValueError("Unknown mapping")
    result = []
    for group in groups:
        placements = [tuple((q, *tile) for q, tile in zip(perm, group))
                      for perm in permutations(range(len(edges)), len(group))]
        # Identity sharing is invariant with K offset. A full legal tile suffices.
        result.append(min(placements, key=lambda t: input_words(t, mode, 0, min(R, shape[1]), True)[0]))
    return tuple(result)


@lru_cache(maxsize=8192)
def beats(tiles, rows):
    """Output-word counts at each enabled clock, including weight preload."""
    duration = max(m + 2*rows + n - 2 for _, _, m, _, n in tiles)
    counts = [0] * duration
    for _, _, m, _, n in tiles:
        for i in range(m):
            for j in range(n):
                counts[2*rows - 1 + i+j] += 1
    return tuple(counts)


def serve(counts, rate, credit=16):
    """Whole-beat token-bucket sink, with no word reordering; return elapsed/credit."""
    elapsed = 0
    for words in counts:
        if words > 16:
            raise ValueError("A result beat exceeds physical lane count")
        credit = min(16, credit + rate)
        stalls = max(0, ceil((words-credit)/rate))
        credit = min(16, credit + stalls*rate) - words
        elapsed += 1 + stalls
    return elapsed, credit


def serve_final(counts, result_rate, result_credit, acc_rate, acc_credit):
    """Final tile proceeds only when accumulation and result service both accept.

    Assumes a same-cycle accumulator read/add/forward path. Its physical timing
    must be checked in RTL; accumulator_latency can charge extra tile latency.
    """
    elapsed=0
    for words in counts:
        result_credit=min(16,result_credit+result_rate)
        acc_credit=min(16,acc_credit+acc_rate)
        stalls=max(0,ceil((words-result_credit)/result_rate),ceil((words-acc_credit)/acc_rate))
        result_credit=min(16,result_credit+stalls*result_rate)-words
        acc_credit=min(16,acc_credit+stalls*acc_rate)-words
        elapsed+=1+stalls
    return elapsed,result_credit,acc_credit


def estimate(shape, mode="combined", mapping="balanced", options=Options()):
    """Estimate one complete GEMM, first input word through last accepted result.

    Proposed accumulation drains final values after each output-tile group.
    Proposed double buffering reserves 128 B words for *every* comparison arm;
    the current RTL has only 64. A capacity stays 128 words (halved per bank),
    and all arms reserve 256 INT32 output words. No cross-GEMM prefetch.
    """
    if len(shape) != 3 or any(type(x) is not int or x <= 0 for x in shape):
        raise ValueError("Expected positive integer M,K,N")
    R = GEOMETRIES[mode][0]
    groups = rounds(tuple(shape), mode, mapping, options.double_buffer)
    end = previous_start = None
    credit = accumulator_credit = 16
    counters = dict(load=0, hidden_load=0, compute=0, stalls=0, accept=0,
                    drain=0, source_words=0, delivered_words=0,
                    partial_words=0, result_words=0, macs=0, jobs=0)
    peak_a = peak_output = 0
    for tiles in groups:
        peak_a = max(peak_a, sum(m*R for _, _, m, _, _ in tiles))
        outputs = sum(m*n for _, _, m, _, n in tiles)
        peak_output = max(peak_output, outputs)
        for k0 in range(0, shape[1], R):
            k = min(R, shape[1]-k0)
            # Absolute K offset cannot change identity sharing within one job.
            src, delivered = input_words(tiles, mode, 0, k, options.multicast)
            load = ceil(src/options.operand_rate) - (1 if options.operand_rate == 0.5 else 0)
            old_end = end or 0
            load_start = previous_start if options.double_buffer and previous_start is not None else old_end
            start = max(old_end, load_start + load)
            waiting = start-old_end
            credit = min(16, credit + (waiting+1)*options.result_rate)
            accumulator_credit = min(16, accumulator_credit + (waiting+1)*options.accumulator_rate)
            previous_start = start+1  # one descriptor-accept clock
            pattern = beats(tiles, R)
            final = k0+k == shape[1]
            if options.accumulate and options.stream_final and final:
                elapsed, credit, accumulator_credit = serve_final(
                    pattern,options.result_rate,credit,options.accumulator_rate,accumulator_credit)
                elapsed += options.accumulator_latency
                credit = min(16,credit+options.accumulator_latency*options.result_rate)
                accumulator_credit = min(16,accumulator_credit+options.accumulator_latency*options.accumulator_rate)
            elif options.accumulate:
                elapsed, accumulator_credit = serve(pattern, options.accumulator_rate, accumulator_credit)
                elapsed += options.accumulator_latency
                accumulator_credit = min(16, accumulator_credit + options.accumulator_latency*options.accumulator_rate)
                credit = min(16, credit + elapsed*options.result_rate)
            else:
                elapsed, credit = serve(pattern, options.result_rate, credit)
            end = previous_start+elapsed
            counters["load"] += load
            counters["hidden_load"] += load-waiting
            counters["compute"] += len(pattern)
            counters["stalls"] += elapsed-len(pattern)
            counters["accept"] += 1
            counters["source_words"] += src
            counters["delivered_words"] += delivered
            counters["partial_words"] += outputs
            counters["macs"] += outputs*k
            counters["jobs"] += 1
        if options.accumulate and not options.stream_final:
            # Conservative, serialized final-buffer drain: no free burst credit.
            drain = ceil(outputs/options.result_rate)
            end += drain
            accumulator_credit = min(16, accumulator_credit + drain*options.accumulator_rate)
            counters["drain"] += drain
            credit = 0
            counters["result_words"] += outputs
        elif options.accumulate:
            counters["result_words"] += outputs
        else:
            counters["result_words"] += outputs * ceil(shape[1]/R)
    assert counters["macs"] == shape[0]*shape[1]*shape[2]
    assert peak_a*(2 if options.double_buffer else 1) <= 128
    assert peak_output <= 256
    assert end == sum(counters[x] for x in ("load", "compute", "stalls", "accept", "drain"))-counters["hidden_load"]
    return dict(cycles=end, peak_a_words=peak_a, peak_output_words=peak_output, **counters)
