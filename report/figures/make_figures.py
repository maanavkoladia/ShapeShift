"""Generate the report's data figures from the repository's result files.

Run from the repository root:  .venv/bin/python report/figures/make_figures.py
Every plotted value is read from a results CSV; nothing is typed in by hand.

  kernels.png  <- results_study128/csv/gemm_128x128_w128.csv  (Phase 1 kernel profiling)
  replay.png   <- rtl/study/results/replay.csv                 (RTL sequence replay)
  memory.png   <- results_memory/layer_tuned_comparison.csv    (128x128 matched memory)
"""
import csv
import math
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent

# Categorical slots in fixed order (validated for colour-vision deficiency); gray = baseline.
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
GRAY, INK, INK2 = "#9c9c9c", "#27323a", "#565b60"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 300, "savefig.bbox": "tight", "legend.frameon": False,
})


def rows(path):
    with open(ROOT / path, newline="") as f:
        return list(csv.DictReader(f))


# 1. Phase 1: where the PE-cycles go for illustrative DNN kernels on the fixed 128x128 array.
KERNELS = [  # (M, K, N), label
    ((128, 768, 768), "BERT-base projection"),
    ((128, 64, 128), "BERT-base attention scores"),
    ((128, 128, 64), "BERT-base attention × values"),
    ((197, 768, 2304), "ViT-B/16 fused QKV"),
    ((197, 64, 197), "ViT-B/16 attention scores"),
    ((784, 1152, 128), "ResNet-50 3×3 conv, 28×28"),
    ((3136, 576, 64), "ResNet-50 3×3 conv, 56×56"),
    ((3136, 64, 256), "ResNet-50 1×1 expand, 56×56"),
    ((12544, 147, 64), "ResNet-50 7×7 stem"),
    ((49, 4608, 512), "ResNet-50 3×3 conv, 7×7"),
    ((1, 2048, 1000), "ResNet-50 final FC, batch 1"),
    ((1, 4096, 4096), "LLaMA-7B projection, 1 token"),
]
PARTS = [
    ("cap_useful_macs", "Useful MACs", BLUE),
    ("cap_preload_idle", "Weight preload", ORANGE),
    ("cap_spatial_unused_rows", "Unused rows (K)", AQUA),
    ("cap_spatial_unused_cols", "Unused columns (N)", YELLOW),
    ("cap_exec_temporal_idle", "Fill / drain", MAGENTA),
]


def kernels():
    by = {}
    for r in rows("results_study128/csv/gemm_128x128_w128.csv"):
        by[(int(r["M"]), int(r["K"]), int(r["N"]))] = r
    fig, ax = plt.subplots(figsize=(6.6, 3.9))
    for i, (shape, label) in enumerate(KERNELS[::-1]):
        r = by[shape]
        cap = float(r["capacity_pe_cycles"])
        left = 0.0
        for key, name, col in PARTS:
            w = 100 * float(r[key]) / cap
            ax.barh(i, w, left=left, color=col, height=0.72, edgecolor="white", linewidth=1,
                    label=name if i == 0 else None)
            left += w
        assert abs(left - 100) < 1e-6, (shape, left)
        u = 100 * float(r["mac_utilization"])
        ax.text(101, i, f"{u:.2f}%", va="center", fontsize=9, color=INK)
    ax.set_yticks(range(len(KERNELS)),
                  [f"{l}  {s[0]},{s[1]},{s[2]}" for s, l in KERNELS[::-1]], fontsize=8.5)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of PE-cycles (%)")
    ax.text(101, len(KERNELS) - 0.35, "util.", fontsize=8.5, color=INK2)
    ax.tick_params(axis="y", length=0)
    ax.legend(ncol=5, loc="lower center", bbox_to_anchor=(0.42, 1.0), fontsize=8, handlelength=1.2,
              columnspacing=1.0)
    fig.savefig(OUT / "kernels.png")
    plt.close(fig)


# 2. RTL replay: geomean speedup over fixed, with win counts.
def replay():
    data = rows("rtl/study/results/replay.csv")
    fixed = {(r["seq"], r["P"], r["W"]): int(r["total"]) for r in data if r["policy"] == "fixed"}
    sp = defaultdict(list)
    for r in data:
        if r["policy"] != "fixed":
            sp[(r["policy"], r["mcast"])].append(fixed[(r["seq"], r["P"], r["W"])] / int(r["total"]))
    pols = [("always_four", "Always\nsplit"), ("python_selected", "Python\nscheduler"),
            ("rtl_oracle", "RTL-cost\nscheduler")]
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    for off, mc, name, col in ((-0.2, "False", "Unicast writes", GRAY), (0.2, "True", "Multicast writes", BLUE)):
        for i, (p, _) in enumerate(pols):
            v = sp[(p, mc)]
            assert len(v) == 12, (p, mc, len(v))
            g = math.exp(sum(map(math.log, v)) / len(v))
            wins = sum(x > 1 for x in v)
            ax.bar(i + off, g - 1, bottom=1, width=0.38, color=col, edgecolor="white", linewidth=1,
                   label=name if i == 0 else None)
            y = g + (0.008 if g >= 1 else -0.008)
            ax.text(i + off, y, f"{g:.3f}×\n{wins}/12", ha="center", va="bottom" if g >= 1 else "top",
                    fontsize=6.5, color=INK)
    ax.axhline(1.0, color=INK, lw=0.8)
    ax.set_xticks(range(len(pols)), [l for _, l in pols])
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0.6, 1.26)
    ax.set_ylabel("Speedup over fixed")
    ax.spines["bottom"].set_visible(False)
    ax.legend(ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=7.5, handlelength=1.2)
    fig.savefig(OUT / "replay.png")
    plt.close(fig)


# 3. 128x128 matched memory: % fewer cycles than layer-tuned fixed.
def memory():
    data = rows("results_memory/layer_tuned_comparison.csv")
    wl = [("resnet50", "ResNet-50"), ("vgg16", "VGG-16"), ("decoder_prefill", "Decoder\nprefill"),
          ("decoder_decode", "Decoder\ndecode")]
    sc = [("backing_limited", "32 / 128", BLUE), ("onchip_limited", "128 / 32", ORANGE), ("wide", "128 / 128", AQUA)]
    val = {(r["scenario"], r["workload"]): 100 * (1 - int(r["optimal_cycles"]) / int(r["fixed_cycles"])) for r in data}
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    for j, (s, name, col) in enumerate(sc):
        xs = [i + (j - 1) * 0.27 for i in range(len(wl))]
        ys = [val[(s, w)] for w, _ in wl]
        ax.bar(xs, ys, width=0.25, color=col, edgecolor="white", linewidth=1, label=name)
        for x, y in zip(xs, ys):
            ax.text(x, y + 0.5, f"{y:.1f}", ha="center", va="bottom", fontsize=6.5, color=INK, rotation=90)
    ax.set_xticks(range(len(wl)), [l for _, l in wl])
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, 35)
    ax.set_ylabel("% fewer cycles than fixed")
    ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=7.5, handlelength=1.2,
              columnspacing=0.8, title="Backing / on-chip words per cycle", title_fontsize=7.5)
    fig.savefig(OUT / "memory.png")
    plt.close(fig)


if __name__ == "__main__":
    for f in (kernels, replay, memory):
        f()
    print("wrote kernels.png, replay.png, memory.png")
