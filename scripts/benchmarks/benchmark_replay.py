"""Replay long and mixed-length serving traces under matched memory budgets."""
import argparse
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from time import perf_counter, perf_counter_ns

from scripts import REPO_ROOT
from scripts.benchmarks.benchmark_memory import POLICIES, SWITCH, profile
from scripts.benchmarks.benchmark_scheduler import write_csv
from systolic import Gemm
from systolic.fabric import ceildiv, measured_wave
from systolic.fast_scheduler import optimal_plans_fast
from systolic.memory import MemoryConfig, MemoryFabric
from systolic.scheduler import Layer, geometry, greedy_plans, transformer_layers


SCENARIOS = {
    "backing_limited": (32, 128, 32),
    "onchip_limited": (128, 32, 32),
    "latency_stress": (16, 64, 96),
}
SETTINGS = dict(blocks=12, hidden=1024, heads=16, feed_forward=4096)
CLOCK_MHZ = 1000


@dataclass(frozen=True)
class Request:
    phase: str
    contexts: tuple

    def bucketed(self, width):
        if self.phase == "prefill":
            return self
        return Request(self.phase, tuple(ceildiv(context, width) * width for context in self.contexts))


def workloads():
    return {
        "long_prompt": (Request("prefill", (1024,)),
                        *(Request("decode", (context,)) for context in range(1025, 1033))),
        "mixed_decode": tuple(Request("decode", tuple(context + offset for context in (63, 257, 1023, 2049)))
                              for offset in range(4)),
    }


def request_layers(request):
    if len(request.contexts) == 1:
        context = request.contexts[0]
        return tuple(transformer_layers(context if request.phase == "prefill" else 1,
                                        context, **SETTINGS))
    # Independent KV caches for each sequence. Only the projections batch together.
    batch = len(request.contexts)
    hidden = SETTINGS["hidden"]
    heads = SETTINGS["heads"]
    head_dim = hidden // heads
    ff = SETTINGS["feed_forward"]
    layers = []
    for block in range(1, SETTINGS["blocks"] + 1):
        name = f"block{block}"
        layers.append(Layer(f"{name}.qkv", Gemm(batch, hidden, 3 * hidden)))
        for sequence, context in enumerate(request.contexts, start=1):
            for head in range(1, heads + 1):
                prefix = f"{name}.seq{sequence}.head{head}"
                layers.append(Layer(f"{prefix}.scores", Gemm(1, head_dim, context)))
                layers.append(Layer(f"{prefix}.values", Gemm(1, context, head_dim)))
        layers.extend((
            Layer(f"{name}.attention_output", Gemm(batch, hidden, hidden)),
            Layer(f"{name}.ff_up", Gemm(batch, hidden, ff)),
            Layer(f"{name}.ff_down", Gemm(batch, ff, hidden)),
        ))
    return tuple(layers)


class Catalog:
    """Retain measured plan/memory-policy options for one bandwidth setting."""

    def __init__(self, bandwidth):
        backing, onchip, latency = bandwidth
        self.fabrics = {name: MemoryFabric(MemoryConfig(backing, onchip, latency, **options))
                        for name, options in POLICIES.items()}
        self.measurements = {}
        self.best = {}

    def add(self, shape):
        if shape not in self.measurements:
            measured = {name: profile(fabric, shape) for name, fabric in self.fabrics.items()}
            first = next(iter(measured.values()))
            self.measurements[shape] = measured
            self.best[shape] = {
                plan: min(measured, key=lambda memory: measured[memory][plan]["cycles"])
                for plan in first
            }

    def costs(self, shapes):
        return [{plan: self.measurements[shape][memory][plan]["cycles"]
                 for plan, memory in self.best[shape].items()} for shape in shapes]

    def exact_settings(self, shapes, path):
        return tuple((plan, self.best[shape][plan]) for shape, plan in zip(shapes, path, strict=True))

    def score(self, shapes, path, initial):
        cycles = changes = backing_words = memory_wait = 0
        mode = initial
        for shape, (plan, memory) in zip(shapes, path, strict=True):
            measured = self.measurements[shape][memory][plan]
            changed = mode != geometry(plan)
            cycles += measured["cycles"] + changed * SWITCH
            changes += changed
            backing_words += sum(measured[key] for key in ("backing_a_words", "backing_b_words",
                                                            "backing_output_words"))
            memory_wait += measured["input_stall_cycles"] + measured["output_service_cycles"]
            mode = geometry(plan)
        return cycles, changes, backing_words, memory_wait, mode


def replay(catalog, requests, shapes_by_request, policy, cache=None, bucket_width=64):
    results = []
    initial = "combined"
    if policy == "sequence_oracle":
        flattened = tuple(shape for request in requests for shape in shapes_by_request[request])
        started = perf_counter_ns()
        plans = optimal_plans_fast(catalog.costs(flattened), SWITCH)
        oracle = iter(catalog.exact_settings(flattened, plans))
        oracle_time = (perf_counter_ns() - started) / 1e6
    for index, request in enumerate(requests, start=1):
        shapes = shapes_by_request[request]
        started = perf_counter_ns()
        cache_hit = False
        representative = request
        if policy == "sequence_oracle":
            path = tuple(next(oracle) for _ in shapes)
            planning_ms = oracle_time if index == 1 else 0
        elif policy == "bucketed":
            representative = request.bucketed(bucket_width)
            key = representative, initial
            cache_hit = key in cache
            if not cache_hit:
                bucket_shapes = shapes_by_request[representative]
                plans = optimal_plans_fast(catalog.costs(bucket_shapes), SWITCH, initial)
                cache[key] = catalog.exact_settings(bucket_shapes, plans)
            path = cache[key]
        else:
            if policy == "fixed":
                plans = ("combined",) * len(shapes)
            elif policy == "greedy":
                plans = greedy_plans(catalog.costs(shapes), SWITCH, initial)
            elif policy == "request_exact":
                plans = optimal_plans_fast(catalog.costs(shapes), SWITCH, initial)
            else:
                raise ValueError(f"Unknown policy {policy!r}")
            path = catalog.exact_settings(shapes, plans)
        if policy != "sequence_oracle":
            # Give the fixed comparison an already prepared per-layer memory policy.
            planning_ms = 0 if policy == "fixed" else (perf_counter_ns() - started) / 1e6
        cycles, changes, words, waits, final = catalog.score(shapes, path, initial)
        results.append(dict(index=index, phase=request.phase, contexts="/".join(map(str, request.contexts)),
                            representative="/".join(map(str, representative.contexts)),
                            layers=len(shapes), cycles=cycles, mode_changes=changes,
                            backing_words=words, memory_wait_cycles=waits,
                            initial_mode=initial, final_mode=final, cache_hit=cache_hit,
                            planning_ms=planning_ms))
        initial = final
    return results


def run_suite(catalog, requests, traces):
    for policy in ("fixed", "greedy", "request_exact", "sequence_oracle"):
        yield policy, replay(catalog, requests, traces, policy), None
    for width in (32, 64, 128):
        cache = {}
        cold = replay(catalog, requests, traces, "bucketed", cache, width)
        observations = [replay(catalog, requests, traces, "bucketed", cache, width)
                        for _ in range(7)]
        warm = observations[0]
        for index, row in enumerate(warm):
            row["planning_ms"] = median(trial[index]["planning_ms"] for trial in observations)
        if not all(row["cache_hit"] for row in warm):
            raise RuntimeError("Warm replay missed an already compiled path")
        if [row["cycles"] for row in cold] != [row["cycles"] for row in warm]:
            raise RuntimeError("Path effects changed when schedules were cached")
        yield f"bucket_{width}_cold", cold, width
        yield f"bucket_{width}_warm", warm, width


def summarize(timings, fixed_cycles, oracle_cycles, uses_cache):
    cycles = sum(row["cycles"] for row in timings)
    if cycles < oracle_cycles:
        raise RuntimeError("Replay beat the sequence-wide measured optimum")
    first, *rest = timings
    planning = sum(row["planning_ms"] for row in timings)
    execution_ms = cycles / (CLOCK_MHZ * 1000)
    return dict(cycles=cycles, fewer_cycles_vs_fixed=1 - cycles / fixed_cycles,
                excess_cycles_vs_oracle=cycles / oracle_cycles - 1,
                planning_ms=planning, execution_ms=execution_ms,
                planning_plus_execution_ms=planning + execution_ms,
                first_request_ms=first["planning_ms"] + first["cycles"] / (CLOCK_MHZ * 1000),
                later_request_mean_ms=sum(row["planning_ms"] + row["cycles"] / (CLOCK_MHZ * 1000)
                                          for row in rest) / len(rest),
                cache_misses=sum(not row["cache_hit"] for row in timings) if uses_cache else None)


def benchmark():
    traces = workloads()
    requests = set(request for stream in traces.values() for request in stream)
    requests.update(request.bucketed(width) for width in (32, 64, 128) for request in tuple(requests))
    shapes_by_request = {request: tuple(layer.shape for layer in request_layers(request))
                         for request in sorted(requests, key=lambda item: (item.phase, item.contexts))}
    summaries, timing_steps, profiling = [], [], []
    for name, bandwidth in SCENARIOS.items():
        print(f"Profiling {name}", flush=True)
        measured_wave.cache_clear()
        catalog = Catalog(bandwidth)
        start = perf_counter()
        for shapes in shapes_by_request.values():
            for shape in dict.fromkeys(shapes):
                catalog.add(shape)
        profiling.append(dict(scenario=name, seconds=round(perf_counter() - start, 4),
                              shapes=len(catalog.measurements),
                              plan_policy_profiles=sum(len(options) for measured in catalog.measurements.values()
                                                       for options in measured.values())))
        print(f"Replaying {name}", flush=True)
        for workload, stream in traces.items():
            suites = list(run_suite(catalog, stream, shapes_by_request))
            rows_by_policy = {policy: rows for policy, rows, _ in suites}
            fixed_cycles = sum(row["cycles"] for row in rows_by_policy["fixed"])
            oracle_cycles = sum(row["cycles"] for row in rows_by_policy["sequence_oracle"])
            for policy, steps, width in suites:
                tuning_requests = stream if width is None else tuple(request.bucketed(width) for request in stream)
                shapes = {shape for request in tuning_requests for shape in shapes_by_request[request]}
                required = sum(len(catalog.measurements[shape][memory]) for shape in shapes
                               for memory in POLICIES)
                if policy == "fixed":
                    required = len(shapes) * len(POLICIES)
                summaries.append(dict(scenario=name, workload=workload, policy=policy,
                                      candidate_profiles=required,
                                      **summarize(steps, fixed_cycles, oracle_cycles, width is not None)))
                timing_steps.extend(dict(scenario=name, workload=workload, policy=policy, **row)
                                    for row in steps)
    return summaries, timing_steps, profiling


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results_replay"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    summaries, timing_steps, profiling = benchmark()
    write_csv(args.output / "comparison.csv", summaries)
    write_csv(args.output / "requests.csv", timing_steps)
    write_csv(args.output / "profiling.csv", profiling)
    root = REPO_ROOT
    sources = ("scripts/benchmarks/benchmark_replay.py", "scripts/benchmarks/benchmark_memory.py", "systolic/model.py",
               "systolic/fabric.py", "systolic/memory.py", "systolic/fast_scheduler.py",
               "systolic/scheduler.py")
    manifest = dict(clock_mhz=CLOCK_MHZ, switch_cycles=SWITCH, model=SETTINGS, memory_scenarios=SCENARIOS,
                    policies=POLICIES, comparisons=len(summaries), request_rows=len(timing_steps),
                    runtime_seconds=round(perf_counter() - started, 2),
                    source_sha256_normalized_lf={source: sha256((root / source).read_text(
                        encoding="utf-8").encode()).hexdigest() for source in sources})
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(summaries)} comparisons in {manifest['runtime_seconds']} seconds", flush=True)


if __name__ == "__main__":
    main()
