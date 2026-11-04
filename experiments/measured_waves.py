"""Exact memoization of independent waves executed by the ORIGINAL simulator.

No cycle/utilization formula is used here. Full GEMMs are reduced in precisely
the source model's N/M/K loop order. The original model is never modified.
This adapter only supports shape-only runs on its audited fixed configuration.
"""
import base64
from collections import Counter
import json
import struct
import zlib

from systolic import Config, Gemm, Simulator

CONFIG = Config(rows=64, cols=64, wave_rows=128)
COUNTERS = ("cycles", "preload_cycles", "execution_cycles", "waves", "useful_macs",
            "weights_in", "activations_in", "partial_outputs")


def wave_keys(m,k,n):
    for n0 in range(0,n,CONFIG.cols):
        for m0 in range(0,m,CONFIG.wave_rows):
            for k0 in range(0,k,CONFIG.rows):
                yield (min(CONFIG.wave_rows,m-m0), min(CONFIG.rows,k-k0),
                       min(CONFIG.cols,n-n0))


def measure_wave(key):
    result = Simulator(CONFIG).run(Gemm(*key))
    flat = [v for row in result["pe_mac_counts"] for v in row]
    # Little-endian unsigned 64-bit counts; retain all simulator PE measurements.
    packed = base64.b64encode(zlib.compress(struct.pack("<4096Q", *flat))).decode("ascii")
    return {"key": list(key), "summary": result["summary"], "pe_counts_u64le_zlib_base64": packed}


def pe_counts(record):
    raw = zlib.decompress(base64.b64decode(record["pe_counts_u64le_zlib_base64"]))
    return struct.unpack("<4096Q", raw)


def compose(m,k,n,cache,include_pe=False):
    frequencies = Counter(wave_keys(m,k,n))
    totals = {name:0 for name in COUNTERS}
    final_outputs = 0
    counts = [0]*4096 if include_pe else None
    # All counters are sums of measured values, not predicted wave timings.
    for key, repetitions in frequencies.items():
        record = cache[key]
        for name in COUNTERS:
            totals[name] += repetitions * record["summary"][name]
        if include_pe:
            for i,value in enumerate(pe_counts(record)):
                counts[i] += repetitions*value
    # Only the last K wave contributes final outputs; all contribute partials.
    last_k = (k-1)%CONFIG.rows+1
    for n0 in range(0,n,CONFIG.cols):
        for m0 in range(0,m,CONFIG.wave_rows):
            key = (min(CONFIG.wave_rows,m-m0), last_k, min(CONFIG.cols,n-n0))
            final_outputs += cache[key]["summary"]["final_outputs"]
    totals["final_outputs"] = final_outputs
    totals["mac_utilization"] = totals["useful_macs"] / (4096*totals["cycles"])
    totals["execution_mac_utilization"] = totals["useful_macs"] / (4096*totals["execution_cycles"])
    if totals["useful_macs"] != m*k*n or final_outputs != m*n:
        raise RuntimeError("Composed MAC/output conservation failed")
    return totals,counts


def validate_composition(cache):
    """Compare cached execution with untouched full runs, including all 4096 PEs."""
    checks = [(1,1,1),(3,65,65),(64,64,64),(129,65,65),(197,147,71),
              (257,129,129),(128,256,128)]
    reports = []
    for m,k,n in checks:
        for key in set(wave_keys(m,k,n)):
            if key not in cache:
                cache[key] = measure_wave(key)
        expected = Simulator(CONFIG).run(Gemm(m,k,n))
        totals,counts = compose(m,k,n,cache,True)
        for name,value in totals.items():
            if value != expected["summary"][name]:
                raise RuntimeError(f"Composition mismatch for {(m,k,n)}: {name}")
        flat = [v for row in expected["pe_mac_counts"] for v in row]
        if counts != flat:
            raise RuntimeError("Composed per-PE counts mismatch")
        reports.append({"M":m,"K":k,"N":n,"status":"pass", "cycles":totals["cycles"]})
    return reports
