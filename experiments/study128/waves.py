"""Exact memoization of independent waves run by the ORIGINAL simulator.

The unmodified model loops N tile -> M wave -> K tile, clears all PE state at
the start of every wave, and (in shape-only mode) behaves identically for
identical (mt, kt, nt) wave shapes. So a GEMM's counters are exactly the sum of
its waves' measured counters. Each distinct wave is run once with
`Simulator(Config(rows, cols, wave_rows)).run(Gemm(mt, kt, nt))`. A wave with
mt <= wave_rows, kt <= rows and nt <= cols is a single wave in the original
model. No cycle formula is used anywhere in this module.

This is only valid for this model's serial, stateless, shape-only waves.
validate_composition() checks it against uncached full-GEMM runs.
"""
import base64
from collections import Counter
import struct
import zlib

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from systolic import Config, Gemm, Simulator  # noqa: E402

COUNTERS = ("cycles", "preload_cycles", "execution_cycles", "waves", "useful_macs",
            "weights_in", "activations_in", "partial_outputs")
PE_FIELD = "pe_counts_u32le_zlib_base64"


def model_config(cfg):
    return Config(rows=cfg.rows, cols=cfg.cols, wave_rows=cfg.wave_rows)


# ---------------------------------------------------------------- tiling
def wave_keys(cfg, m, k, n):
    """Enumerate waves in the model's own loop order (used for validation)."""
    for n0 in range(0, n, cfg.cols):
        for m0 in range(0, m, cfg.wave_rows):
            for k0 in range(0, k, cfg.rows):
                yield (min(cfg.wave_rows, m - m0), min(cfg.rows, k - k0), min(cfg.cols, n - n0))


def _tiles(dim, tile):
    out = Counter()
    if dim // tile:
        out[tile] += dim // tile
    if dim % tile:
        out[dim % tile] += 1
    return out


def wave_frequencies(cfg, m, k, n):
    """Exact multiset of wave shapes, computed by counting rather than enumeration.

    This equals Counter(wave_keys(...)). The equality is checked in validation.
    It is integer tile counting, not a timing model.
    """
    tm, tk, tn = _tiles(m, cfg.wave_rows), _tiles(k, cfg.rows), _tiles(n, cfg.cols)
    return {(mt, kt, nt): cm * ck * cn
            for mt, cm in tm.items() for kt, ck in tk.items() for nt, cn in tn.items()}


def final_wave_frequencies(cfg, m, k, n):
    """Waves that are the LAST K tile of their (N tile, M wave); only they emit final outputs."""
    last_k = (k - 1) % cfg.rows + 1
    tm, tn = _tiles(m, cfg.wave_rows), _tiles(n, cfg.cols)
    return {(mt, last_k, nt): cm * cn for mt, cm in tm.items() for nt, cn in tn.items()}


# ---------------------------------------------------------------- measuring
def pack_counts(flat):
    if max(flat, default=0) >= 2**32:
        raise OverflowError("PE count exceeds uint32")
    return base64.b64encode(zlib.compress(struct.pack(f"<{len(flat)}I", *flat), 9)).decode("ascii")


def unpack_counts(record, pes):
    raw = zlib.decompress(base64.b64decode(record[PE_FIELD]))
    return struct.unpack(f"<{pes}I", raw)


def measure_wave(job):
    """Worker entry: job = (rows, cols, wave_rows, (mt, kt, nt))."""
    rows, cols, wave_rows, key = job
    result = Simulator(Config(rows=rows, cols=cols, wave_rows=wave_rows)).run(Gemm(*key))
    flat = [v for row in result["pe_mac_counts"] for v in row]
    return {"config": [rows, cols, wave_rows], "key": list(key),
            "summary": result["summary"], PE_FIELD: pack_counts(flat)}


def wave_stats(record, cfg):
    """Per-wave quantities measured from raw per-PE counters (no formulas)."""
    counts = unpack_counts(record, cfg.pes)
    R, C = cfg.rows, cfg.cols
    row_active = [any(counts[r * C:(r + 1) * C]) for r in range(R)]
    col_active = [any(counts[c::C]) for c in range(C)]
    active_pes = R * C - counts.count(0)
    zero_row_pes = C * (R - sum(row_active))
    # Every nonzero PE lies in an active row, so the zero PEs inside active rows
    # are exactly (active rows * C) - active PEs.
    zero_col_pes = sum(row_active) * C - active_pes
    s = record["summary"]
    return dict(active_pes=active_pes, active_rows=sum(row_active), active_cols=sum(col_active),
                zero_row_pes=zero_row_pes, zero_col_pes_in_active_rows=zero_col_pes,
                max_pe_macs=max(counts), min_active_pe_macs=min((v for v in counts if v), default=0),
                sum_pe_macs=sum(counts),
                exec_cycles=s["execution_cycles"], preload_cycles=s["preload_cycles"],
                macs=s["useful_macs"])


# ---------------------------------------------------------------- composing
def compose(cfg, m, k, n, cache, stats):
    """Sum measured wave counters into whole-GEMM counters and a capacity breakdown.

    cache: {key: record}; stats: {key: wave_stats}. Returns a dict of totals.
    """
    freq = wave_frequencies(cfg, m, k, n)
    totals = {name: 0 for name in COUNTERS}
    brk = dict(cap_useful_macs=0, cap_preload_idle=0, cap_spatial_unused_rows=0,
               cap_spatial_unused_cols=0, cap_exec_temporal_idle=0)
    act = dict(sum_wave_active_pes=0)
    for key, rep in freq.items():
        summary = cache[key]["summary"]
        for name in COUNTERS:
            totals[name] += rep * summary[name]
        st = stats[key]
        brk["cap_useful_macs"] += rep * st["macs"]
        brk["cap_preload_idle"] += rep * cfg.pes * st["preload_cycles"]
        brk["cap_spatial_unused_rows"] += rep * st["zero_row_pes"] * st["exec_cycles"]
        brk["cap_spatial_unused_cols"] += rep * st["zero_col_pes_in_active_rows"] * st["exec_cycles"]
        brk["cap_exec_temporal_idle"] += rep * (st["active_pes"] * st["exec_cycles"] - st["macs"])
        act["sum_wave_active_pes"] += rep * st["active_pes"]
    totals["final_outputs"] = sum(rep * cache[key]["summary"]["final_outputs"]
                                  for key, rep in final_wave_frequencies(cfg, m, k, n).items())
    cap = cfg.pes * totals["cycles"]
    totals["mac_utilization"] = totals["useful_macs"] / cap
    totals["execution_mac_utilization"] = totals["useful_macs"] / (cfg.pes * totals["execution_cycles"])
    if totals["useful_macs"] != m * k * n or totals["final_outputs"] != m * n:
        raise RuntimeError(f"Composed MAC/output conservation failed for {(m, k, n)} on {cfg.name}")
    if sum(brk.values()) != cap:
        raise RuntimeError(f"Capacity breakdown does not sum for {(m, k, n)} on {cfg.name}")
    totals.update(brk)
    totals["distinct_waves"] = len(freq)
    totals["mean_wave_active_pes"] = act["sum_wave_active_pes"] / totals["waves"]
    return totals


def compose_pe_counts(cfg, m, k, n, cache):
    """Whole-GEMM per-PE MAC counts (flat, row-major) from stored raw wave counters."""
    total = [0] * cfg.pes
    for key, rep in wave_frequencies(cfg, m, k, n).items():
        for i, v in enumerate(unpack_counts(cache[key], cfg.pes)):
            if v:
                total[i] += rep * v
    return total
