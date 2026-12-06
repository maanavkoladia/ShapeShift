"""Profile published small-LLM dimensions and lowered CNN training GEMMs."""
import argparse
import json
from pathlib import Path
from time import perf_counter

from scripts.benchmarks.benchmark_partitions import MEMORY_POLICIES, collect, compare, raw_rows
from scripts.benchmarks.benchmark_scheduler import write_csv
from systolic import Gemm
from systolic.scheduler import Layer


def smollm2_layers(tokens, context):
    """SmolLM2-135M dimensions, with fused QKV and gate/up projections."""
    for block in range(1, 31):
        name = f"block{block}"
        yield Layer(f"{name}.qkv", Gemm(tokens, 576, (9 + 2 * 3) * 64))
        for head in range(1, 10):
            yield Layer(f"{name}.head{head}.scores", Gemm(tokens, 64, context))
            yield Layer(f"{name}.head{head}.values", Gemm(tokens, context, 64))
        yield Layer(f"{name}.attention_output", Gemm(tokens, 576, 576))
        yield Layer(f"{name}.gate_up", Gemm(tokens, 576, 2 * 1536))
        yield Layer(f"{name}.ff_down", Gemm(tokens, 1536, 576))
    # Both traces generate one next-token distribution.
    yield Layer("last_token_logits", Gemm(1, 576, 49152))


def training_gemms(width):
    """One synthetic 14×14 bottleneck, lowered as dense GEMMs."""
    forward = (Layer("reduce", Gemm(196, 256, width)),
               Layer("conv3x3", Gemm(196, 9 * width, width)),
               Layer("expand", Gemm(196, width, 256)))
    backward = []
    for layer in reversed(forward):
        m, k, n = layer.shape.m, layer.shape.k, layer.shape.n
        backward.extend((Layer(f"{layer.name}.dA", Gemm(m, n, k)),
                         Layer(f"{layer.name}.dB", Gemm(k, m, n))))
    return forward + tuple(backward)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results_small_models"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    workloads = dict(smollm2_prefill=tuple(smollm2_layers(128, 128)),
                     smollm2_decode=tuple(smollm2_layers(1, 128)),
                     training_dense=training_gemms(64), training_reduced=training_gemms(47))
    library = collect(128, 2, (32, 128), workloads, (1,), MEMORY_POLICIES)
    arms = dict(fixed_max=("fixed", (1,)), legacy_max=("legacy", (1,)))
    comparisons = list(compare(library, workloads, arms, (16,)))
    profiles = list(raw_rows(library, "backing_limited", 128))
    write_csv(args.output / "comparison.csv", comparisons)
    write_csv(args.output / "profiles.csv", profiles)
    write_csv(args.output / "workloads.csv", [
        dict(workload=name, layer=layer.name, m=layer.shape.m, k=layer.shape.k, n=layer.shape.n)
        for name, layers in workloads.items() for layer in layers])
    (args.output / "manifest.json").write_text(json.dumps(dict(
        profiles=len(profiles), comparisons=len(comparisons),
        workloads={name: len(layers) for name, layers in workloads.items()},
        runtime_seconds=round(perf_counter() - started, 2)), indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
