"""Deterministic, deduplicated GEMM sets for the 128x128 study.

C[M,N] = A[M,K] B[K,N]. Categories are nonexclusive metadata on unique
(M,K,N) rows. Every DNN/LLM-labelled shape is ILLUSTRATIVE: dimensions are
derived from publicly stated layer hyperparameters (hidden size, FFN width,
head dim, token count, im2col of a conv layer). They are not traced kernels,
and real frameworks may fuse, batch, or split these GEMMs differently.
"""
from dataclasses import dataclass, field


@dataclass
class Workload:
    m: int
    k: int
    n: int
    categories: set = field(default_factory=set)
    labels: set = field(default_factory=set)

    @property
    def key(self):
        return (self.m, self.k, self.n)


# Boundary-probing values around multiples of 128 (and some of 64 / 256).
AXIS_VALUES = [1, 2, 4, 8, 16, 32, 63, 64, 65, 96, 127, 128, 129, 192, 255, 256, 257,
               383, 384, 385, 511, 512, 513, 767, 768, 769, 1023, 1024, 1025]
AXIS_M_EXTRA = [1536, 2047, 2048, 2049]          # M beyond the largest wave length
AXIS_CONTEXTS = [128, 512]                       # value of the two fixed axes

# Illustrative projection (K, N) pairs, with their sources.
PROJECTIONS = [
    (768, 3072, "BERT-base/ViT-B-like FFN expand (hidden 768, FFN 3072)"),
    (3072, 768, "BERT-base/ViT-B-like FFN contract"),
    (1024, 4096, "BERT-large-like FFN expand (hidden 1024, FFN 4096)"),
    (4096, 4096, "LLaMA-7B-like attention projection (hidden 4096)"),
    (4096, 11008, "LLaMA-7B-like FFN up/gate (hidden 4096, FFN 11008)"),
    (11008, 4096, "LLaMA-7B-like FFN down"),
    (8192, 8192, "LLaMA-2-70B-like attention projection (hidden 8192)"),
    (8192, 28672, "LLaMA-2-70B-like FFN up/gate (FFN 28672)"),
    (28672, 8192, "LLaMA-2-70B-like FFN down"),
]
SMALL_BATCH_M = [1, 2, 4, 8, 16, 32, 128]        # decode / small-batch rows
LONG_PROMPT_M = [512, 1024, 2048, 4096]          # prefill / long-prompt rows

DNN = [
    (128, 768, 768, "BERT-base-like projection, seq 128"),
    (128, 768, 2304, "BERT-base-like fused QKV, seq 128"),
    (128, 768, 3072, "BERT-base-like FFN expand, seq 128"),
    (128, 3072, 768, "BERT-base-like FFN contract, seq 128"),
    (128, 64, 128, "BERT-base-like attention scores per head, seq 128"),
    (128, 128, 64, "BERT-base-like attention-weighted values per head, seq 128"),
    (197, 768, 2304, "ViT-B/16-like fused QKV, 197 tokens"),
    (197, 768, 3072, "ViT-B/16-like FFN expand, 197 tokens"),
    (197, 3072, 768, "ViT-B/16-like FFN contract, 197 tokens"),
    (197, 64, 197, "ViT-B/16-like attention scores per head"),
    (12544, 147, 64, "ResNet-50-like 7x7 stem conv, im2col, batch 1"),
    (3136, 576, 64, "ResNet-50-like 3x3 conv at 56x56, im2col"),
    (3136, 64, 256, "ResNet-50-like 1x1 expand at 56x56"),
    (784, 1152, 128, "ResNet-50-like 3x3 conv at 28x28, im2col"),
    (196, 2304, 256, "ResNet-50-like 3x3 conv at 14x14, im2col"),
    (49, 4608, 512, "ResNet-50-like 3x3 conv at 7x7, im2col"),
    (49, 512, 2048, "ResNet-50-like 1x1 expand at 7x7"),
    (1, 2048, 1000, "ResNet-50-like final FC, batch 1"),
]


class Builder:
    def __init__(self):
        self.cases = {}

    def add(self, m, k, n, category, label=""):
        w = self.cases.setdefault((m, k, n), Workload(m, k, n))
        w.categories.add(category)
        if label:
            w.labels.add(label)

    def result(self):
        return [self.cases[key] for key in sorted(self.cases)]


def add_comparison(add):
    """Representative set run on EVERY array configuration (~110 shapes)."""
    for d in (16, 32, 64, 128, 256, 512, 1024, 2048):
        add(d, d, d, "cmp_square")
    for m in (1, 8, 32, 63, 64, 65, 127, 128, 129, 255, 256, 257,
              511, 512, 513, 1023, 1024, 1025, 2048):
        add(m, 256, 256, "cmp_m_axis")
    for d in (1, 8, 16, 32, 63, 64, 65, 127, 128, 129, 255, 256, 257, 512, 1024):
        add(256, d, 256, "cmp_k_axis")
        add(256, 256, d, "cmp_n_axis")
    for m, k, n in [(2048, 1024, 8), (2048, 1024, 32), (2048, 1024, 128),
                    (1024, 128, 16)]:
        add(m, k, n, "cmp_skinny")
        add(n, k, m, "cmp_wide")
    for m, k, n in [(197, 300, 71), (100, 1000, 333), (383, 129, 257), (50, 77, 500),
                    (711, 333, 129), (129, 129, 129), (255, 383, 511)]:
        add(m, k, n, "cmp_irregular")
    for m, k, n, label in DNN:
        if label.startswith("ResNet-50-like final"):
            continue
        add(m, k, n, "cmp_dnn_illustrative", label)
    for m in (1, 8, 32, 128, 512, 1024, 2048):
        for k, n, label in PROJECTIONS[3:6]:
            add(m, k, n, "cmp_llm_projection", label)


def comparison_workloads():
    b = Builder()
    add_comparison(lambda m, k, n, cat, label="": b.add(m, k, n, cat, label))
    for w in b.cases.values():
        w.categories.add("comparison")
    return b.result()


def baseline_workloads():
    """128x128 / wave_rows=128 baseline: full M,N grid plus every category."""
    b = Builder()
    for m in range(1, 257):
        for n in range(1, 257):
            b.add(m, 128, n, "mn_grid")
    squares = [1, 2, 4, 8, 16, 32, 48, 64, 96, 127, 128, 129, 160, 192, 255, 256, 257,
               384, 511, 512, 513, 768, 1024, 2048]
    for d in squares:
        for k in (64, 128, 256, 512, 1024):
            b.add(d, k, d, "square")
    for large in (512, 1024, 2048):
        for small in (1, 8, 16, 32, 64, 96, 128):
            for k in (128, 512, 1024):
                b.add(large, k, small, "skinny")
                b.add(small, k, large, "wide")
    irregular = [7, 13, 27, 50, 71, 100, 127, 129, 150, 197, 224, 255, 257, 300, 383, 385, 500]
    for m in irregular:
        for n in irregular:
            for k in (100, 300):
                b.add(m, k, n, "irregular")
    for m, k, n, label in DNN:
        b.add(m, k, n, "dnn_illustrative", label)
    for k, n, label in PROJECTIONS:
        large = max(k, n) >= 8192
        for m in SMALL_BATCH_M:
            b.add(m, k, n, "small_batch_inference", label)
            if large:
                b.add(m, k, n, "large_feature", label)
        for m in LONG_PROMPT_M:
            b.add(m, k, n, "long_prompt", label)
            if large:
                b.add(m, k, n, "large_feature", label)
    for ctx in AXIS_CONTEXTS:
        for d in AXIS_VALUES + AXIS_M_EXTRA:
            b.add(d, ctx, ctx, f"m_axis_ctx{ctx}")
        for d in AXIS_VALUES:
            b.add(ctx, d, ctx, f"k_axis_ctx{ctx}")
            b.add(ctx, ctx, d, f"n_axis_ctx{ctx}")
    # Representative cases with direct cycle traces / per-PE maps (traces.py).
    for m, k, n in [(128, 128, 128), (129, 128, 128), (128, 129, 128), (128, 128, 129),
                    (1024, 128, 8), (8, 256, 512), (197, 300, 71)]:
        b.add(m, k, n, "trace_case")
    add_comparison(lambda m, k, n, cat, label="": b.add(m, k, n, cat, label))
    for w in b.cases.values():
        if any(c.startswith("cmp_") for c in w.categories):
            w.categories.add("comparison")
    return b.result()


def workloads_for(cfg, baseline_cfg):
    return baseline_workloads() if cfg == baseline_cfg else comparison_workloads()
