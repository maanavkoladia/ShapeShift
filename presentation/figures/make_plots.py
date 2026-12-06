"""Generate slide plots from the repository's result files.

Run from the repository root:  .venv/bin/python presentation/figures/make_plots.py
Every plotted value is read from a results file; nothing is typed in by hand.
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

GRAY, BLUE, ORANGE, AQUA = "#9c9c9c", "#257de0", "#f47230", "#00b894"
INK, INK2 = "#191919", "#666666"
plt.rcParams.update({
    "font.size": 18, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": False, "figure.dpi": 200, "savefig.bbox": "tight", "legend.frameon": False,
})


def rows(path):
    with open(ROOT / path, newline="") as f:
        return list(csv.DictReader(f))


def bar_label(ax, bars, fmt):
    for b in bars:
        w = b.get_width() if b.get_height() < b.get_width() / 50 else None
        ax.annotate(fmt(b.get_height()), (b.get_x() + b.get_width() / 2, b.get_height()),
                    xytext=(0, 3), textcoords="offset points", ha="center", va="bottom",
                    color=INK, fontsize=16)


# 1. Tile-boundary cliff: cycles vs M at K=N=128 on the fixed 128x128 array.
def cliff():
    want = {m for m in range(112, 145)}
    pts = {}
    for r in rows("results_study128/csv/gemm_128x128_w128.csv"):
        if r["K"] == "128" and r["N"] == "128" and int(r["M"]) in want:
            pts[int(r["M"])] = (int(r["cycles"]), float(r["mac_utilization"]))
    ms = sorted(pts)
    fig, ax = plt.subplots(figsize=(6.2, 4))
    ax.step(ms, [pts[m][0] for m in ms], where="post", color=BLUE, lw=2.5)
    for m, dy in ((128, -78), (129, -62)):
        c, u = pts[m]
        ax.plot([m], [c], "o", ms=9, color=BLUE, mec="white", mew=2)
        ax.annotate(f"M={m}: {c} cycles\n{100*u:.2f}% utilization", (m, c), xytext=(-110 if m == 128 else 14, dy),
                    textcoords="offset points", color=INK, fontsize=16)
    ax.set_xlabel("M (rows streamed), K = N = 128")
    ax.set_ylabel("Cycles")
    ax.set_ylim(0, 1000)
    fig.savefig(OUT / "cliff.png")
    plt.close(fig)


# 2. RTL fixture cycle breakdown.
def fixture():
    sel = {}
    for r in rows("rtl/study/results/port_sweep.csv"):
        if r["shape"].startswith("fixture") and r["P"] == "2" and r["W"] == "8":
            sel[r["variant"]] = r
    order = [("fixed", "Fixed 8×8"), ("four", "4-way, unicast"), ("four+mc", "4-way, multicast")]
    parts = [("load", "Operand load", GRAY), ("accept", "Accept", INK), ("compute", "Compute", BLUE),
             ("out_stall", "Output stall", ORANGE)]
    fig, ax = plt.subplots(figsize=(8, 3.4))
    for i, (v, label) in enumerate(order[::-1]):
        left = 0
        for key, name, col in parts:
            w = int(sel[v][key])
            ax.barh(i, w, left=left, color=col, height=0.6, edgecolor="white", linewidth=2,
                    label=name if i == 0 else None)
            left += w
        ax.text(left + 1.5, i, f"{int(sel[v]['total'])}", va="center", fontsize=20, fontweight="bold", color=INK)
    ax.set_yticks(range(3), [l for _, l in order[::-1]])
    ax.set_xlabel("RTL cycles, GEMM (8,4,8), 2 operand / 8 result words per cycle")
    ax.set_xlim(0, 92)
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.2), fontsize=16)
    fig.savefig(OUT / "fixture.png")
    plt.close(fig)


# 3. Replay geomean speedups.
def replay():
    data = rows("rtl/study/results/replay.csv")
    fixed = {(r["seq"], r["P"], r["W"]): int(r["total"]) for r in data if r["policy"] == "fixed"}
    agg = defaultdict(list)
    for r in data:
        agg[(r["policy"], r["mcast"])].append(fixed[(r["seq"], r["P"], r["W"])] / int(r["total"]))
    gm = {k: math.exp(sum(map(math.log, v)) / len(v)) for k, v in agg.items()}
    pols = [("always_four", "Always\n4-way"), ("python_selected", "Python\nscheduler"),
            ("rtl_oracle", "RTL-cost\nscheduler")]
    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    x = range(len(pols))
    for off, mc, name, col in ((-0.2, "False", "Unicast writes", GRAY), (0.2, "True", "Multicast writes", BLUE)):
        vals = [gm[(p, mc)] for p, _ in pols]
        ax.bar([i + off for i in x], [v - 1 for v in vals], bottom=1.0, width=0.38, color=col,
               edgecolor="white", linewidth=2, label=name)
        for i, v in zip(x, vals):
            ax.annotate(f"{v:.3f}×", (i + off, v), xytext=(0, 4 if v >= 1 else -4), textcoords="offset points",
                        ha="center", va="bottom" if v >= 1 else "top", color=INK, fontsize=16)
    ax.axhline(1.0, color=INK, lw=1.2, ls="--")
    ax.text(2.55, 1.0, "fixed", va="center", color=INK2, fontsize=16)
    ax.set_xticks(list(x), [l for _, l in pols])
    ax.set_ylabel("Speedup over fixed\n(geomean, 12 replays)")
    ax.set_ylim(0.6, 1.2)
    ax.spines["bottom"].set_visible(False)
    ax.tick_params(axis="x", length=0)
    ax.legend(loc="lower right", fontsize=16)
    fig.savefig(OUT / "replay.png")
    plt.close(fig)


# 4. 128x128 matched-memory savings.
def memory():
    data = rows("results_memory/layer_tuned_comparison.csv")
    wl = [("resnet50", "ResNet-50"), ("vgg16", "VGG-16"), ("decoder_prefill", "Decoder\nprefill"),
          ("decoder_decode", "Decoder\ndecode")]
    sc = [("backing_limited", "32/128", GRAY), ("onchip_limited", "128/32", AQUA), ("wide", "128/128", BLUE)]
    val = {(r["scenario"], r["workload"]): 100 * (1 - int(r["optimal_cycles"]) / int(r["fixed_cycles"])) for r in data}
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    for j, (s, name, col) in enumerate(sc):
        bars = ax.bar([1.4 * i + (j - 1) * 0.4 for i in range(len(wl))], [val[(s, w)] for w, _ in wl], width=0.38,
                      color=col, edgecolor="white", linewidth=2, label=f"{name} words/cycle")
        for b in bars:
            ax.annotate(f"{b.get_height():.1f}", (b.get_x() + b.get_width() / 2, b.get_height()), xytext=(0, 3),
                        textcoords="offset points", ha="center", va="bottom", color=INK, fontsize=13)
    ax.set_xticks([1.4 * i for i in range(len(wl))], [l for _, l in wl])
    ax.set_ylabel("% fewer cycles than\nlayer-tuned fixed")
    ax.set_ylim(0, 35)
    ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=16,
              title="memory bandwidth, backing / on-chip", title_fontsize=16)
    fig.savefig(OUT / "memory.png")
    plt.close(fig)


# 5. Planning + execution, decode step.
def planning():
    data = [r for r in rows("results_next_steps/planning.csv")
            if r["workload"] == "decode" and r["clock_mhz"] == "1000" and r["uses"] == "1"]
    by = {r["policy"]: r for r in data}
    order = [("fixed", "Fixed"), ("heuristic", "Cold heuristic"), ("neural", "Cold MLP"),
             ("exact_precompiled", "Cached exact")]
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for i, (p, label) in enumerate(order[::-1]):
        r = by[p]
        total = float(r["total_ms"])
        run = int(r["cycles"]) / 1e6  # cycles at 1 GHz -> ms
        ax.barh(i, run, color=GRAY, height=0.6, edgecolor="white", linewidth=2, label="GEMM execution" if i == 0 else None)
        ax.barh(i, total - run, left=run, color=ORANGE, height=0.6, edgecolor="white", linewidth=2,
                label="Host planning" if i == 0 else None)
        ax.text(total + 0.12, i, f"{total:.2f} ms", va="center", fontsize=19, fontweight="bold", color=INK)
    ax.set_yticks(range(4), [l for _, l in order[::-1]])
    ax.set_xlabel("ms per decode step (execution at assumed 1 GHz)")
    ax.set_xlim(0, 10.5)
    ax.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.18), fontsize=16)
    fig.savefig(OUT / "planning.png")
    plt.close(fig)


# 6. Utilization heatmap over M, N at K=128 (fixed 128x128).
def heatmap():
    import numpy as np
    U = np.full((256, 256), np.nan)
    for r in rows("results_study128/csv/gemm_128x128_w128.csv"):
        m, n = int(r["M"]), int(r["N"])
        if r["K"] == "128" and m <= 256 and n <= 256:
            U[m - 1, n - 1] = 100 * float(r["mac_utilization"])
    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    im = ax.imshow(U, origin="lower", cmap="Blues", extent=(0.5, 256.5, 0.5, 256.5), vmin=0)
    ax.set_xticks([1, 64, 128, 192, 256]); ax.set_yticks([1, 64, 128, 192, 256])
    ax.set_xlabel("N (output columns)"); ax.set_ylabel("M (rows streamed)")
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04); cb.set_label("PE utilization (%)")
    ax.spines[["top", "right"]].set_visible(True)
    fig.savefig(OUT / "heatmap.png")
    plt.close(fig)


if __name__ == "__main__":
    for f in (cliff, fixture, replay, memory, planning, heatmap):
        f()
    print("wrote", sorted(p.name for p in OUT.glob("*.png")))
