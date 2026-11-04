"""Static figures for the 128x128 study (matplotlib, Agg). Measured points only.

    .venv/bin/python experiments/study128/plots.py
"""
import json
import os
from pathlib import Path
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "shapeshift_mpl"))
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
import numpy as np  # noqa: E402

from analyze import CAP, CAP_NAMES, comparison_only, in_cat, load_all  # noqa: E402
from configs import (BASELINE, RECT_FIXED_BUFFER, RECT_FIXED_WAVE, SQUARE_FIXED_BUFFER,  # noqa: E402
                     SQUARE_FIXED_WAVE, WAVE_SWEEP)
from run_study import DEFAULT_OUT  # noqa: E402

PLOTS = DEFAULT_OUT / "plots"
# Validated reference categorical palette (fixed order) and blue sequential ramp.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]
BLUE = LinearSegmentedColormap.from_list("blue_seq", ["#f4f8fd", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5",
                                                      "#256abf", "#184f95", "#0d366b"])
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#d9d8d4"
SURFACE = "#fcfcfb"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9.5, "axes.titlesize": 10.5, "axes.labelcolor": INK,
    "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "lines.linewidth": 2, "lines.markersize": 5.5, "legend.frameon": False,
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.dpi": 170, "figure.dpi": 110})
saved = []


def save(fig, name):
    PLOTS.mkdir(parents=True, exist_ok=True)
    fig.savefig(PLOTS / name, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    saved.append(name)


def key(r):
    return (r["M"], r["K"], r["N"])


def heatmap(base):
    grid = {(r["M"], r["N"]): r for r in in_cat(base, "mn_grid")}
    U = np.array([[100 * grid[m, n]["mac_utilization"] for n in range(1, 257)] for m in range(1, 257)])
    Cy = np.array([[grid[m, n]["cycles"] for n in range(1, 257)] for m in range(1, 257)])
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.6), layout="constrained")
    for ax, Z, title, lab, kw in [
            (axes[0], U, "Overall utilization", "Utilization (%)", dict(vmin=0, vmax=np.ceil(U.max()))),
            (axes[1], np.log10(Cy), "Total cycles (log10)", "log10(total cycles)", {})]:
        im = ax.imshow(Z, origin="lower", extent=(.5, 256.5, .5, 256.5), cmap=BLUE, interpolation="nearest",
                       aspect="equal", **kw)
        for b in (128.5,):
            ax.axvline(b, color="white", lw=1.2, ls="--")
            ax.axhline(b, color="white", lw=1.2, ls="--")
        ax.set(title=title, xlabel="N (columns; tile = 128)", ylabel="M (stream rows; wave = 128)",
               xticks=[1, 64, 128, 192, 256], yticks=[1, 64, 128, 192, 256])
        ax.grid(False)
        fig.colorbar(im, ax=ax, shrink=.85, label=lab)
    fig.suptitle("128×128 array, wave_rows=128, K=128: every M,N in 1..256 (65,536 measured points; no interpolation)\n"
                 "Dashed lines mark the 128/129 tile and wave boundaries", fontsize=11)
    save(fig, "heatmap_mn_util_cycles_128x128_K128.png")

    # Loss components across the grid.
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.6), layout="constrained")
    for ax, c in zip(axes, CAP[1:]):
        Z = np.array([[100 * grid[m, n][c] / grid[m, n]["capacity_pe_cycles"] for n in range(1, 257)]
                      for m in range(1, 257)])
        im = ax.imshow(Z, origin="lower", extent=(.5, 256.5, .5, 256.5), cmap=BLUE, vmin=0, vmax=100,
                       interpolation="nearest", aspect="equal")
        ax.set(title=CAP_NAMES[c], xlabel="N", xticks=[1, 128, 256], yticks=[1, 128, 256])
        ax.grid(False)
    axes[0].set_ylabel("M")
    fig.colorbar(im, ax=axes, shrink=.85, label="Share of PE-cycle capacity (%)")
    fig.suptitle("Where the 128×128 capacity goes (K=128). Unused rows are 0 everywhere because K fills all 128 rows")
    save(fig, "heatmap_mn_capacity_components_128x128_K128.png")


def wave_plots(data):
    shapes = [((1, 4096, 4096), "decode-like M=1"), ((32, 4096, 4096), "M=32 projection"),
              ((512, 4096, 4096), "M=512 projection"), ((2048, 4096, 4096), "M=2048 projection"),
              ((2048, 1024, 8), "skinny N=8"), ((12544, 147, 64), "ResNet-like stem"),
              ((129, 129, 129), "all-tail 129³")]
    ws = [c.wave_rows for c in WAVE_SWEEP]
    tabs = {c.wave_rows: {key(r): r for r in data[c.name]} for c in WAVE_SWEEP}
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), layout="constrained")
    for i, (shp, lab) in enumerate(shapes):
        u = [100 * tabs[w][shp]["mac_utilization"] for w in ws]
        cyc = [tabs[w][shp]["cycles"] / tabs[128][shp]["cycles"] for w in ws]
        kw = dict(color=SERIES[i], marker=MARKERS[i], label=f"{lab} {shp}")
        axes[0].plot(ws, u, **kw)
        axes[1].plot(ws, cyc, **kw)
    xt = [f"{w}\n{w * 128 // 1024}K words" for w in ws]
    for ax in axes:
        ax.set_xscale("log", base=2)
        ax.set_xticks(ws, xt)
        ax.minorticks_off()
        ax.set_xlabel("wave_rows  (A-input and output buffer each = wave_rows·128 words)")
    axes[0].set(ylabel="Overall utilization (%)", title="Utilization vs wave length (128×128)", ylim=(0, None))
    axes[1].set(ylabel="Total cycles ÷ cycles at wave_rows=128", title="Cycles vs wave length (relative to w=128)")
    axes[1].axhline(1, color=MUTED, lw=1, ls=":")
    axes[1].legend(fontsize=8, loc="upper right")
    save(fig, "wave_length_sensitivity_128x128.png")

    # Aggregate: capacity-weighted util by M bucket.
    fig, ax = plt.subplots(figsize=(7.5, 4.5), layout="constrained")
    buckets = [("M ≤ 32", lambda m: m <= 32), ("33 ≤ M ≤ 256", lambda m: 33 <= m <= 256),
               ("257 ≤ M ≤ 1024", lambda m: 257 <= m <= 1024), ("M > 1024", lambda m: m > 1024)]
    for i, (lab, f) in enumerate(buckets):
        vals = []
        for c in WAVE_SWEEP:
            rs = [r for r in data[c.name] if f(r["M"])]
            vals.append(100 * sum(r["useful_macs"] for r in rs) / sum(r["capacity_pe_cycles"] for r in rs))
        ax.plot(ws, vals, color=SERIES[i], marker=MARKERS[i], label=f"{lab} (n={len(rs)})")
    ax.set_xscale("log", base=2)
    ax.set_xticks(ws, [str(w) for w in ws])
    ax.minorticks_off()
    ax.set(xlabel="wave_rows", ylabel="Capacity-weighted utilization (%)", ylim=(0, None),
           title="Comparison set on 128×128: only long-M GEMMs benefit from longer waves")
    ax.legend(fontsize=8)
    save(fig, "wave_length_by_M_bucket_128x128.png")


def size_plots(data):
    shapes = [((128, 4096, 4096), "M=128 proj"), ((2048, 4096, 4096), "M=2048 proj"),
              ((1, 4096, 4096), "M=1 decode-like"), ((2048, 1024, 8), "skinny N=8"),
              ((197, 300, 71), "irregular"), ((12544, 147, 64), "ResNet-like stem")]
    sizes = [c.rows for c in SQUARE_FIXED_WAVE]
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.6), layout="constrained", sharex=True)
    for col, (policy, cfgs) in enumerate((("fixed wave (w=128)", SQUARE_FIXED_WAVE),
                                          ("fixed buffer (16,384 + 16,384 words)", SQUARE_FIXED_BUFFER))):
        tabs = [{key(r): r for r in data[c.name]} for c in cfgs]
        for i, (shp, lab) in enumerate(shapes):
            kw = dict(color=SERIES[i], marker=MARKERS[i], label=f"{lab} {shp}")
            axes[0, col].plot(sizes, [100 * t[shp]["mac_utilization"] for t in tabs], **kw)
            axes[1, col].plot(sizes, [t[shp]["cycles"] for t in tabs], **kw)
        ticks = [f"{c.rows}×{c.cols}\nw={c.wave_rows}" for c in cfgs]
        axes[0, col].set(title=f"Utilization — {policy}", ylabel="Overall utilization (%)", ylim=(0, 100))
        axes[1, col].set(title=f"Total cycles — {policy}", ylabel="Total cycles (log)", yscale="log")
        for ax in axes[:, col]:
            ax.set_xscale("log", base=2)
            ax.set_xticks(sizes, ticks)
            ax.minorticks_off()
    axes[0, 1].legend(fontsize=8, loc="upper right")
    fig.suptitle("Square array sizes (different PE counts: higher utilization ≠ fewer cycles)", fontsize=11)
    save(fig, "array_size_comparison_square.png")

    fig, ax = plt.subplots(figsize=(8, 4.6), layout="constrained")
    for i, (lab, cfgs) in enumerate((("fixed wave", SQUARE_FIXED_WAVE), ("fixed buffer", SQUARE_FIXED_BUFFER))):
        vals = [100 * sum(r["useful_macs"] for r in data[c.name]) / sum(r["capacity_pe_cycles"] for r in data[c.name])
                for c in cfgs]
        ax.plot(sizes, vals, color=SERIES[i], marker=MARKERS[i], label=lab)
        for s, v, c in zip(sizes, vals, cfgs):
            ax.annotate(f"w={c.wave_rows}", (s, v), textcoords="offset points", xytext=(4, 6 if i else -12),
                        fontsize=7.5, color=MUTED)
    ax.set_xscale("log", base=2)
    ax.set_xticks(sizes, [f"{s}×{s}" for s in sizes])
    ax.minorticks_off()
    ax.set(ylabel="Capacity-weighted utilization (%)", ylim=(0, None),
           title="Comparison set: buffer policy changes the size trend")
    ax.legend()
    save(fig, "array_size_policy_aggregate.png")


def equal_pe_plots(data):
    shapes = [((2048, 1024, 8), "skinny"), ((8, 1024, 2048), "wide"), ((128, 64, 128), "attn scores"),
              ((3136, 64, 256), "1x1 conv"), ((128, 4096, 4096), "M=128 proj"), ((2048, 4096, 4096), "M=2048 proj"),
              ((1, 4096, 4096), "M=1 proj"), ((256, 1024, 256), "K=1024"), ((256, 256, 1024), "N=1024"),
              ((197, 300, 71), "irregular"), ((12544, 147, 64), "stem")]
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), layout="constrained", sharey="row")
    x = np.arange(len(shapes))
    width = 0.26
    for col, (policy, cfgs) in enumerate((("fixed wave (w=128)", RECT_FIXED_WAVE),
                                          ("fixed buffer (w=64,128,64)", RECT_FIXED_BUFFER))):
        tabs = [{key(r): r for r in data[c.name]} for c in cfgs]
        for i, (c, t) in enumerate(zip(cfgs, tabs)):
            u = [100 * t[s]["mac_utilization"] for s, _ in shapes]
            rel = [t[s]["cycles"] / tabs[1][s]["cycles"] for s, _ in shapes]
            lab = f"{c.rows}×{c.cols} (w={c.wave_rows})"
            axes[0, col].bar(x + (i - 1) * width, u, width * .92, color=SERIES[i], label=lab)
            axes[1, col].bar(x + (i - 1) * width, rel, width * .92, color=SERIES[i], label=lab)
        axes[0, col].set(title=f"Utilization — {policy}", ylabel="Overall utilization (%)")
        axes[1, col].set(title=f"Cycles relative to 128×128 — {policy}", ylabel="Cycles ÷ 128×128 cycles (log)",
                         yscale="log")
        axes[1, col].axhline(1, color=MUTED, lw=1, ls=":")
        axes[1, col].yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g×"))
        axes[1, col].yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        for ax in axes[:, col]:
            ax.set_xticks(x, [f"{lab}\n{s[0]},{s[1]},{s[2]}" for s, lab in shapes], fontsize=7.5, rotation=40,
                          ha="right")
            ax.grid(axis="x", visible=False)
        axes[0, col].legend(fontsize=8)
    fig.suptitle("Equal-PE arrays (16,384 PEs; rows×cols, rows hold K, columns hold N). Lower cycles = better", fontsize=11)
    save(fig, "equal_pe_rectangular_comparison.png")


def axis_plots(base):
    for axis in ("M", "K", "N"):
        fig, axes = plt.subplots(2, 2, figsize=(13, 7.6), layout="constrained",
                                 gridspec_kw=dict(height_ratios=[1.1, 1]))
        for col, ctx in enumerate((128, 512)):
            rows = sorted(in_cat(base, f"{axis.lower()}_axis_ctx{ctx}"), key=lambda r: r[axis])
            d = [r[axis] for r in rows]
            ax = axes[0, col]
            ax.plot(d, [100 * r["mac_utilization"] for r in rows], color=SERIES[0], marker="o", ms=4,
                    label="utilization (measured points joined)")
            period = 128
            for b in range(period, max(d) + 1, period):
                ax.axvline(b + .5, color=MUTED, lw=.7, ls="--", alpha=.6)
            others = [a for a in "MKN" if a != axis]
            ax.set_xscale("log", base=2)
            ax.set(title=f"{axis} sweep, {others[0]}={others[1]}={ctx}", ylabel="Overall utilization (%)", ylim=(0, None))
            ax2 = axes[1, col]
            bottom = np.zeros(len(rows))
            for i, c in enumerate(CAP):
                v = np.array([100 * r[c] / r["capacity_pe_cycles"] for r in rows])
                ax2.fill_between(d, bottom, bottom + v, step="mid", color=SERIES[i], alpha=.9, label=CAP_NAMES[c],
                                 linewidth=0)
                bottom += v
            ax2.set_xscale("log", base=2)
            ax2.set(ylim=(0, 100), xlabel=f"{axis} (dashed: multiples of 128 + 0.5)", ylabel="Share of capacity (%)",
                    title="Measured capacity breakdown (stacked; step at each measured point)")
            for a in (ax, ax2):
                a.set_xticks([v for v in (1, 8, 64, 128, 256, 512, 1024, 2048) if v <= max(d)])
                a.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
                a.minorticks_off()
        axes[1, 1].legend(fontsize=7.5, loc="lower right", ncol=1)
        fig.suptitle(f"128×128, wave_rows=128: {axis} boundary sweep (other two axes fixed)", fontsize=11)
        save(fig, f"axis_boundary_{axis}_128x128.png")

    # Zoom on the 127/128/129 and 255/256/257 neighbourhoods for all three axes in one compact view.
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3), layout="constrained", sharey=True)
    pts = [127, 128, 129, 255, 256, 257, 511, 512, 513]
    for col, ctx in enumerate((128, 512)):
        ax = axes[col]
        for i, axis in enumerate("MKN"):
            lk = {r[axis]: r for r in in_cat(base, f"{axis.lower()}_axis_ctx{ctx}")}
            ax.plot(range(len(pts)), [100 * lk[p]["mac_utilization"] for p in pts], color=SERIES[i],
                    marker=MARKERS[i], label=f"vary {axis}")
        ax.set_xticks(range(len(pts)), [str(p) for p in pts])
        ax.set(title=f"Boundary neighbourhoods (others = {ctx})", xlabel="value of the varied axis",
               ylabel="Overall utilization (%)", ylim=(0, None))
        ax.legend(fontsize=8)
    save(fig, "axis_boundary_neighbourhoods_128x128.png")


def capacity_breakdown(base, data):
    lk = {key(r): r for r in base}
    shapes = [((128, 128, 128), "aligned"), ((129, 128, 128), "M tail"), ((128, 129, 128), "K tail"),
              ((128, 128, 129), "N tail"), ((1, 128, 128), "M=1"), ((1024, 128, 8), "skinny"),
              ((8, 256, 512), "small M wide"), ((197, 300, 71), "irregular"), ((2048, 4096, 4096), "M=2048 proj"),
              ((1, 4096, 4096), "M=1 proj"), ((12544, 147, 64), "ResNet-like stem"),
              ((197, 768, 2304), "ViT-like QKV"), ((128, 64, 128), "BERT-like attn scores")]
    fig, ax = plt.subplots(figsize=(11, 6.3), layout="constrained")
    y = np.arange(len(shapes))
    left = np.zeros(len(shapes))
    for i, c in enumerate(CAP):
        v = np.array([100 * lk[s][c] / lk[s]["capacity_pe_cycles"] for s, _ in shapes])
        ax.barh(y, v, left=left, color=SERIES[i], label=CAP_NAMES[c], height=.72, edgecolor=SURFACE, linewidth=1.5)
        if c == "cap_useful_macs":
            for yy, vv in zip(y, v):
                ax.text(vv + 0.8 if vv < 8 else vv / 2, yy, f"{vv:.1f}%", va="center",
                        ha="left" if vv < 8 else "center", fontsize=7.5, color="white" if vv >= 8 else INK)
        left += v
    ax.set_yticks(y, [f"{lab}  ({s[0]}, {s[1]}, {s[2]})" for s, lab in shapes])
    ax.invert_yaxis()
    ax.set(xlim=(0, 100), xlabel="Share of PE-cycle capacity (R·C·cycles), %",
           title="Measured capacity breakdown, 128×128, wave_rows=128 (from raw per-PE counters)")
    ax.grid(axis="y", visible=False)
    ax.legend(ncol=5, fontsize=8, loc="upper center", bbox_to_anchor=(.5, -.09))
    save(fig, "capacity_breakdown_128x128.png")

    # Same breakdown across configs for three shapes.
    cfgs = [*SQUARE_FIXED_WAVE, *[c for c in RECT_FIXED_WAVE if c.rows != c.cols], *WAVE_SWEEP[::-1][:2]]
    for shp, tag in (((2048, 4096, 4096), "M2048_K4096_N4096"), ((1, 4096, 4096), "M1_K4096_N4096"),
                     ((197, 300, 71), "M197_K300_N71")):
        fig, ax = plt.subplots(figsize=(10, 4.6), layout="constrained")
        rows = [next(r for r in data[c.name] if key(r) == shp) for c in cfgs]
        y = np.arange(len(cfgs))
        left = np.zeros(len(cfgs))
        for i, c in enumerate(CAP):
            v = np.array([100 * r[c] / r["capacity_pe_cycles"] for r in rows])
            ax.barh(y, v, left=left, color=SERIES[i], label=CAP_NAMES[c], height=.72, edgecolor=SURFACE, linewidth=1.5)
            left += v
        ax.set_yticks(y, [f"{c.rows}×{c.cols}, w={c.wave_rows}  ({r['cycles']:,} cyc)" for c, r in zip(cfgs, rows)])
        ax.invert_yaxis()
        ax.set(xlim=(0, 100), xlabel="Share of PE-cycle capacity, %", title=f"Capacity breakdown across arrays, GEMM {shp}")
        ax.grid(axis="y", visible=False)
        ax.legend(ncol=5, fontsize=7.5, loc="upper center", bbox_to_anchor=(.5, -.14))
        save(fig, f"capacity_breakdown_configs_{tag}.png")


def trace_plots():
    idx_path = DEFAULT_OUT / "traces" / "traces_index.json"
    if not idx_path.exists():
        print("No traces yet; skipping trace plots", flush=True)
        return
    index = json.loads(idx_path.read_text())
    n = len(index)
    cols = 4
    rows_n = -(-n // cols)
    fig, axes = plt.subplots(rows_n, cols, figsize=(15, 3.7 * rows_n), layout="constrained")
    for ax, t in zip(axes.flat, index):
        pe = np.load(DEFAULT_OUT / t["pe_map_file"])
        im = ax.imshow(100 * pe / t["cycles"], cmap=BLUE, vmin=0, vmax=100, origin="upper", interpolation="nearest")
        ax.set(title=f"{t['case']} ({t['M']},{t['K']},{t['N']})\nutil {100 * t['mac_utilization']:.1f}%",
               xlabel="PE column (N)", ylabel="PE row (K)", xticks=[0, 64, 127], yticks=[0, 64, 127])
        ax.grid(False)
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    fig.colorbar(im, ax=axes, shrink=.6, label="Per-PE utilization = PE MACs / total cycles (%)")
    fig.suptitle("Per-PE activity maps, 128×128, wave_rows=128 (direct uncached runs)", fontsize=11)
    save(fig, "pe_activity_maps_128x128.png")

    fig, axes = plt.subplots(n, 1, figsize=(13, 2.1 * n), layout="constrained")
    for i, (ax, t) in enumerate(zip(axes, index)):
        recs = [json.loads(line) for line in (DEFAULT_OUT / t["trace_file"]).open()]
        cyc = np.array([r["cycle"] for r in recs])
        macs = np.array([r["useful_macs"] for r in recs])
        pre = np.array([r["phase"] == "preload" for r in recs])
        ax.fill_between(cyc, 0, 16384, where=pre, step="post", color=GRID, alpha=.8, linewidth=0,
                        label="preload phase")
        ax.plot(cyc, macs, color=SERIES[0], lw=1.1, drawstyle="steps-post", label="useful MACs per cycle")
        ax.set(xlim=(0, len(recs)), ylim=(0, 16384 * 1.05), ylabel="MACs/cycle",
               title=f"{t['case']} ({t['M']},{t['K']},{t['N']}): {t['cycles']:,} cycles, util "
                     f"{100 * t['mac_utilization']:.1f}% — {t['description']}")
        ax.set_yticks([0, 8192, 16384])
        if i == 0:
            ax.legend(fontsize=8, loc="upper right", ncol=2)
    axes[-1].set_xlabel("Cycle (cycle 0 = first preload clock)")
    fig.suptitle("Cycle-by-cycle traces (16,384 = all PEs busy)", fontsize=11)
    save(fig, "cycle_traces_128x128.png")


def main():
    data = load_all()
    base = data[BASELINE.name]
    data = comparison_only(data)  # cross-config plots compare the same 107 shapes
    heatmap(base)
    wave_plots(data)
    size_plots(data)
    equal_pe_plots(data)
    axis_plots(base)
    capacity_breakdown(base, data)
    trace_plots()
    (PLOTS / "plots.txt").write_text("\n".join(saved) + "\n")
    print("Saved: " + ", ".join(saved), flush=True)


if __name__ == "__main__":
    main()
