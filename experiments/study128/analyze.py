"""Generate summary.json, derived comparison CSVs, and analysis.md from measured CSVs.

    .venv/bin/python experiments/study128/analyze.py
"""
import csv
import json
import math
from pathlib import Path
import statistics
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from configs import (A_BUFFER_BUDGET_WORDS, BASELINE, OUT_BUFFER_BUDGET_WORDS, RECT_FIXED_BUFFER,  # noqa: E402
                     RECT_FIXED_WAVE, SQUARE_FIXED_BUFFER, SQUARE_FIXED_WAVE, WAVE_SWEEP, all_configs)
from run_study import DEFAULT_OUT  # noqa: E402
from validate import read_csv  # noqa: E402

OUT = DEFAULT_OUT
CAP = ["cap_useful_macs", "cap_preload_idle", "cap_spatial_unused_rows",
       "cap_spatial_unused_cols", "cap_exec_temporal_idle"]
CAP_NAMES = {"cap_useful_macs": "useful MACs", "cap_preload_idle": "weight-loading idle",
             "cap_spatial_unused_rows": "unused rows (K)", "cap_spatial_unused_cols": "unused columns (N)",
             "cap_exec_temporal_idle": "fill/drain/forwarding idle"}
LOSS_AXIS = {"cap_preload_idle": "M (per-wave preload not amortized)",
             "cap_spatial_unused_rows": "K (rows idle)", "cap_spatial_unused_cols": "N (columns idle)",
             "cap_exec_temporal_idle": "M (short stream vs fill/drain)"}


def load_all():
    return {cfg.name: read_csv(OUT / "csv" / f"gemm_{cfg.name}.csv") for cfg in all_configs()}


def cats(r):
    return r["categories"].split(";")


def comparison_only(data):
    out = {k: [r for r in v if "comparison" in cats(r)] for k, v in data.items()}
    shapes = {name: {(r["M"], r["K"], r["N"]) for r in rows} for name, rows in out.items()}
    if len({frozenset(s) for s in shapes.values()}) != 1:
        raise RuntimeError("Comparison sets differ between configs")
    return out


def in_cat(rows, name):
    return [r for r in rows if name in cats(r)]


def mean_u(rows):
    return 100 * statistics.mean(r["mac_utilization"] for r in rows)


def wtd_u(rows):
    return 100 * sum(r["useful_macs"] for r in rows) / sum(r["capacity_pe_cycles"] for r in rows)


def frac(r, k):
    return r[k] / r["capacity_pe_cycles"]


def geomean(values):
    return math.exp(statistics.mean(math.log(v) for v in values))


def pct(x, d=2):
    return f"{100 * x:.{d}f}"


def md_table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---:" if i else "---" for i in range(len(header))) + "|"]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return lines


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def comparison_long(data):
    """One row per (comparison GEMM, config) with study membership."""
    from configs import config_studies
    out = []
    for cfg in all_configs():
        for r in data[cfg.name]:
            if "comparison" not in cats(r):
                continue
            row = {k: r[k] for k in ("config", "array_rows", "array_cols", "wave_rows", "physical_pes",
                                     "a_buffer_words_required", "out_buffer_words_required", "M", "K", "N",
                                     "categories", "labels", "cycles", "preload_cycles", "execution_cycles",
                                     "waves", "useful_macs", "mac_utilization", "execution_mac_utilization",
                                     "weights_in", "activations_in", *CAP)}
            row["studies"] = ";".join(config_studies(cfg))
            out.append(row)
    return out


def analyze():
    data = load_all()
    base = data[BASELINE.name]
    lk = {(r["M"], r["K"], r["N"]): r for r in base}
    manifest = json.loads((OUT / "manifest.json").read_text())
    validation_path = OUT / "validation" / "validation_report.json"
    validation = json.loads(validation_path.read_text()) if validation_path.exists() else None
    (OUT / "derived").mkdir(exist_ok=True)
    long_rows = comparison_long(data)
    write_csv(OUT / "derived" / "comparison_all_configs.csv", long_rows)

    S = {}  # summary.json
    lines = []
    L = lines.append
    grid = in_cat(base, "mn_grid")
    worst = sorted(base, key=lambda r: (r["mac_utilization"], r["M"], r["K"], r["N"]))[:5]
    best = sorted(base, key=lambda r: (-r["mac_utilization"], r["M"], r["K"], r["N"]))[:5]
    n_best_ties = sum(r["mac_utilization"] == best[0]["mac_utilization"] for r in base)
    total_rows = sum(len(v) for v in data.values())
    # Cross-config sections must compare the SAME shapes: restrict every config
    # (including the baseline, which carries ~66k extra rows) to the comparison set.
    data = comparison_only(data)
    S.update(status=manifest["status"], configurations=len(data), gemm_config_rows=total_rows,
             unique_gemm_shapes=len(base), comparison_shapes=len(data[WAVE_SWEEP[0].name]),
             baseline=dict(config=BASELINE.name, gemms=len(base), mean_utilization_percent=mean_u(base),
                           capacity_weighted_utilization_percent=wtd_u(base),
                           mn_grid_mean_percent=mean_u(grid), mn_grid_weighted_percent=wtd_u(grid),
                           worst_five=[{k: r[k] for k in ("M", "K", "N", "mac_utilization", "cycles")} for r in worst],
                           best_five=[{k: r[k] for k in ("M", "K", "N", "mac_utilization", "cycles")} for r in best],
                           best_value_ties=n_best_ties))

    L("# ShapeShift 128×128 data-collection study")
    L("")
    L(f"**Dataset status: {manifest['status'].upper()}.** Configurations: **{len(data)}**. "
      f"Unique GEMM shapes: **{len(base):,}** (all are on the baseline; {S['comparison_shapes']} of them form the "
      f"comparison set that runs on every configuration). GEMM×configuration rows: **{total_rows:,}**.")
    if validation:
        L(f"Validation: **{validation['status'].upper()}**. See `validation/validation_report.json`.")
    L("")
    L("## 1. Method and provenance")
    L("")
    L(f"- Source of truth: the unmodified `systolic/model.py` (SHA-256 `{manifest['simulator_sha256']}`). "
      "C[M,N] = A[M,K]·B[K,N] on a stationary-RHS array. **K maps to physical rows, N to physical columns, "
      "and M streams through time in waves of at most `wave_rows`.** Loop order is N tile → M wave → K tile. "
      "Each wave preloads R rows of weights and then executes serially with fill and drain. There is no overlap "
      "between waves.")
    L("- Each distinct wave shape (m_t, k_t, n_t) of every GEMM on every configuration was run cycle by cycle "
      "through `Simulator(Config(rows, cols, wave_rows)).run(Gemm(...))`. GEMM counters are exact sums of the "
      "measured wave counters, weighted by the integer tile counts. No analytical timing was substituted. "
      "Before any memoized measurement, each configuration had to pass uncached full-GEMM prechecks "
      "(`validation/precheck_cached_vs_direct.json`). Further direct checks on every configuration appear in the "
      "validation report.")
    L("- **Utilization** (the original definition) = useful MACs / (R·C·total cycles). It includes preload "
      "and counts every physical PE. Fractions are reported in %. *Capacity-weighted* means "
      "ΣMACs / Σcapacity over a set.")
    L("- `weights_in` / `activations_in` count words that cross the **array boundary**. They are not DRAM traffic, "
      "and no memory system is modeled.")
    L("- Workloads labelled BERT/ViT/ResNet/LLaMA-like are **illustrative**. Their shapes come from published layer "
      "hyperparameters, not traced kernels.")
    L("")
    L("### Directly reported model counters vs. derived metrics")
    L("")
    L("Direct counters (summed over waves): `cycles`, `preload_cycles`, `execution_cycles`, `waves`, `useful_macs`, "
      "`weights_in`, `activations_in`, `partial_outputs`, `final_outputs`, and per-PE MAC counts (raw, per wave, in "
      "`waves/*.jsonl`).")
    L("")
    L("Derived metrics (each a stated function of the measured counters):")
    L("")
    L("- `capacity_pe_cycles` = R·C·cycles.")
    L("- Capacity breakdown, summed over waves, using each wave's raw per-PE counters. The five terms add up exactly "
      "to the capacity (this is checked for every row):")
    L("  - `cap_useful_macs`: measured MACs.")
    L("  - `cap_preload_idle` = R·C·preload_cycles. The model performs no MACs during weight loading.")
    L("  - `cap_spatial_unused_rows` = (PEs in rows with zero MACs in that wave) × wave execution cycles. "
      "These rows lie past the active K depth and only forward partial sums.")
    L("  - `cap_spatial_unused_cols` = (zero-MAC PEs inside active rows) × wave execution cycles. "
      "These columns lie past the active N width.")
    L("  - `cap_exec_temporal_idle` = (active PEs × execution cycles) − MACs. These are fill, drain, and "
      "forwarding cycles of PEs that do compute in that wave.")
    L("- `mean_active_pes_per_cycle` = MACs/cycles. `pes_ever_active`, `max_pe_macs`, and `max_pe_utilization` "
      "come from the composed per-PE counts.")
    L("- `a_buffer_words_required` = wave_rows·R and `out_buffer_words_required` = wave_rows·C. These are the "
      "capacities required by the schedule, as stated in `docs/architecture.md`. They are not simulated SRAMs.")
    L("- `m_waves`, `k_tiles`, `n_tiles`, and the `*_tail` columns are integer tiling descriptors.")
    L("")

    # ---------------------------------------------------------------- baseline
    L("## 2. Baseline: fixed 128×128, wave_rows = 128")
    L("")
    L(f"- Unweighted mean utilization over all {len(base):,} baseline GEMMs: **{mean_u(base):.3f}%**.")
    L(f"- Capacity-weighted utilization (ΣMACs/Σcapacity): **{wtd_u(base):.3f}%**.")
    L(f"- Dense M,N grid (M,N = 1..256, K = 128; {len(grid):,} points): mean **{mean_u(grid):.3f}%**, "
      f"capacity-weighted **{wtd_u(grid):.3f}%**.")
    L("- These means describe this experiment design, not a production workload mix. The dense grid dominates "
      "the unweighted mean.")
    L("")
    fmt = lambda r: [r["M"], r["K"], r["N"], pct(r["mac_utilization"], 4), f"{r['cycles']:,}",  # noqa: E731
                     r["waves"], f"{r['useful_macs']:,}"]
    hdr = ["M", "K", "N", "Util %", "Cycles", "Waves", "MACs"]
    L("### Five worst baseline GEMMs")
    L("")
    lines.extend(md_table(hdr, [fmt(r) for r in worst]))
    L("")
    L("### Five best baseline GEMMs")
    L("")
    lines.extend(md_table(hdr, [fmt(r) for r in best]))
    L("")
    L(f"{n_best_ties} baseline GEMMs tie at the best value. Ties are broken by (M,K,N), so the list above is not "
      "a set of unique optima. Every tying case consists only of full (128,128,128) waves: in this model, a "
      "full wave is the most efficient unit, and K or N multiples of 128 repeat it.")
    L("")
    cat_names = ["mn_grid", "square", "skinny", "wide", "irregular", "dnn_illustrative",
                 "small_batch_inference", "long_prompt", "large_feature",
                 "m_axis_ctx128", "k_axis_ctx128", "n_axis_ctx128", "m_axis_ctx512", "k_axis_ctx512", "n_axis_ctx512"]
    L("### Categories (nonexclusive)")
    L("")
    crow = []
    S["baseline"]["categories"] = {}
    for c in cat_names:
        sub = in_cat(base, c)
        crow.append([c, len(sub), f"{mean_u(sub):.2f}", f"{wtd_u(sub):.2f}",
                     pct(min(r['mac_utilization'] for r in sub)), pct(max(r['mac_utilization'] for r in sub))])
        S["baseline"]["categories"][c] = dict(n=len(sub), mean=mean_u(sub), weighted=wtd_u(sub))
    lines.extend(md_table(["Category", "GEMMs", "Mean %", "Weighted %", "Min %", "Max %"], crow))
    L("")

    # Where good / poor: grid quadrants + loss attribution.
    def quad(mlo, mhi, nlo, nhi):
        return [r for r in grid if mlo <= r["M"] <= mhi and nlo <= r["N"] <= nhi]
    L("### Where the 128×128 baseline does well and poorly (M,N grid, K = 128)")
    L("")
    qrows = []
    for label, q in [("M ≤ 32, N ≤ 32", quad(1, 32, 1, 32)), ("M ≤ 32, N 97–128", quad(1, 32, 97, 128)),
                     ("M 97–128, N ≤ 32", quad(97, 128, 1, 32)), ("M 97–128, N 97–128", quad(97, 128, 97, 128)),
                     ("M 129–160, N 97–128", quad(129, 160, 97, 128)), ("M 97–128, N 129–160", quad(97, 128, 129, 160)),
                     ("M 225–256, N 225–256", quad(225, 256, 225, 256))]:
        means = {k: statistics.mean(frac(r, k) for r in q) for k in CAP}
        qrows.append([label, len(q), f"{mean_u(q):.2f}"] + [pct(means[k], 1) for k in CAP[1:]])
    lines.extend(md_table(["Region", "GEMMs", "Mean util %", "Preload %", "Unused rows %", "Unused cols %",
                           "Fill/drain %"], qrows))
    L("")
    a128 = lk[(128, 128, 128)]
    L(f"- **Best regime:** waves that fill all 128 columns (N a multiple of 128 or just below it) and use the "
      f"full 128-row M wave. One aligned (128,128,128) wave reaches **{pct(a128['mac_utilization'])}%**: "
      f"{a128['cycles']} cycles, of which {a128['preload_cycles']} are preload. Its capacity breaks down as "
      f"{pct(frac(a128, 'cap_preload_idle'), 1)}% preload, {pct(frac(a128, 'cap_exec_temporal_idle'), 1)}% "
      "fill/drain, and 0% spatially unused. This ceiling comes from serial weight loading, the 128-row wave cap, "
      "and drain through the full array height.")
    L("- **Poor regimes:** (i) small N leaves columns idle, and longer M cannot recover them. (ii) Small M "
      "spends most of each wave on preload and fill/drain. (iii) Just past a multiple of 128 in N, a near-empty "
      "extra N tile pays full preload and drain costs. Just past a multiple of 128 in M, a near-empty extra wave "
      "does the same.")
    L("")
    # Dominant loss per grid point.
    dom = {}
    for r in grid:
        k = max(CAP[1:], key=lambda c: r[c])
        dom[k] = dom.get(k, 0) + 1
    S["baseline"]["grid_dominant_loss_counts"] = {CAP_NAMES[k]: v for k, v in dom.items()}
    L("Largest non-useful capacity component, per M,N grid point:")
    L("")
    lines.extend(md_table(["Dominant loss", "Grid points", "Axis implicated"],
                          [[CAP_NAMES[k], v, LOSS_AXIS[k]] for k, v in sorted(dom.items(), key=lambda kv: -kv[1])]))
    L("")
    L("At K = 128, a K tile always fills every row. All row-idle capacity in the grid is therefore zero, and grid "
      "losses come only from M (preload amortization, fill/drain) and from N (columns).")
    L("")

    # ---------------------------------------------------------------- axis attribution
    L("## 3. Which axis causes each utilization drop (one-axis sweeps on the baseline)")
    L("")
    L("Each sweep varies one axis while the other two stay fixed at 128 or 512, so the axis that moves causes any "
      "change. The capacity components show the mechanism. Δ is measured from the aligned value to the next "
      "point.")
    L("")
    S["axis_boundaries"] = {}
    for axis in ("M", "K", "N"):
        for ctx in (128, 512):
            rows = [r for r in in_cat(base, f"{axis.lower()}_axis_ctx{ctx}")]
            rows.sort(key=lambda r: r[axis])
            by = {r[axis]: r for r in rows}
            out = []
            for edge in (128, 256, 512, 1024):
                if edge in by and edge + 1 in by:
                    a, b = by[edge], by[edge + 1]
                    grew = max(CAP[1:], key=lambda c: frac(b, c) - frac(a, c))
                    out.append([f"{edge}→{edge + 1}", pct(a['mac_utilization']), pct(b['mac_utilization']),
                                f"{100 * (b['mac_utilization'] - a['mac_utilization']):+.2f}",
                                f"{a['cycles']:,}→{b['cycles']:,}", CAP_NAMES[grew]])
                    S["axis_boundaries"][f"{axis}{edge}->{edge + 1}_ctx{ctx}"] = dict(
                        before=a["mac_utilization"], after=b["mac_utilization"], cycles_before=a["cycles"],
                        cycles_after=b["cycles"], growing_loss=CAP_NAMES[grew])
            L(f"**{axis} sweep (other axes = {ctx})**")
            L("")
            lines.extend(md_table(["Step", "Util before %", "Util after %", "Δ pp", "Cycles", "Loss that grew"], out))
            L("")
    m128 = {d: lk[(d, 128, 128)] for d in (1, 32, 127, 128, 129, 2048, 2049)}
    L(f"- **M** is temporal. Utilization rises with M up to the wave cap (M = 1: {pct(m128[1]['mac_utilization'])}%; "
      f"M = 128: {pct(m128[128]['mac_utilization'])}%). M = 129 adds a one-row wave that pays a full "
      f"preload and fill/drain ({pct(m128[129]['mac_utilization'])}%). Beyond the cap, utilization oscillates "
      "with period 128, and the size of the dip shrinks as more full waves amortize it "
      f"(M = 2049: {pct(m128[2049]['mac_utilization'])}%). M never idles rows or columns.")
    L("- **K** is spatial in rows. For K < 128, the single K tile leaves 128 − K rows idle; they only forward sums. Past 128, a K tail "
      "(e.g. K = 129 → a 1-deep tile) idles 127 rows for a whole wave, and partial sums still drain through the "
      "full array height. Because full K tiles repeat identical full waves, K-multiples of 128 have identical "
      "utilization.")
    L("- **N** is spatial in columns. The behavior mirrors K, with columns instead of rows. A thin N tail costs "
      "slightly less than a thin K tail, because execution length depends on n_t (m + R + n_t − 2) but not on "
      "k_t.")
    L("")

    # ---------------------------------------------------------------- wave length
    L("## 4. Wave-length sensitivity (128×128, comparison set)")
    L("")
    L("Buffer requirements follow the architecture contract: A-input = wave_rows·128 words and "
      "output = wave_rows·128 words.")
    L("")
    wrows = []
    S["wave_sweep"] = {}
    base_cmp = {(r["M"], r["K"], r["N"]): r for r in data[BASELINE.name] if "comparison" in cats(r)}
    for cfg in WAVE_SWEEP:
        rs = data[cfg.name]
        ratios = [r["cycles"] / base_cmp[(r["M"], r["K"], r["N"])]["cycles"] for r in rs]
        big = [r for r in rs if r["M"] >= 1024]
        S["wave_sweep"][cfg.wave_rows] = dict(a_words=cfg.a_buffer_words, out_words=cfg.out_buffer_words,
                                              mean=mean_u(rs), weighted=wtd_u(rs),
                                              geomean_cycles_vs_w128=geomean(ratios),
                                              weighted_M_ge_1024=wtd_u(big))
        wrows.append([cfg.wave_rows, f"{cfg.a_buffer_words:,}", f"{cfg.out_buffer_words:,}", f"{mean_u(rs):.2f}",
                      f"{wtd_u(rs):.2f}", f"{wtd_u(big):.2f}", f"{geomean(ratios):.3f}",
                      f"{sum(x < 1 for x in ratios)}/{sum(x == 1 for x in ratios)}/{sum(x > 1 for x in ratios)}"])
    lines.extend(md_table(["wave_rows", "A buf words", "Out buf words", "Mean util %", "Weighted util %",
                           "Weighted, M≥1024 %", "Geomean cycles ÷ w128", "Faster/same/slower vs w128"], wrows))
    L("")
    pick = [(1, 4096, 4096), (32, 4096, 4096), (128, 4096, 4096), (512, 4096, 4096), (2048, 4096, 4096),
            (2048, 1024, 8), (12544, 147, 64), (129, 129, 129)]
    trow = []
    for shp in pick:
        vals = []
        for cfg in WAVE_SWEEP:
            r = next(x for x in data[cfg.name] if (x["M"], x["K"], x["N"]) == shp)
            vals.append(f"{pct(r['mac_utilization'], 1)} / {r['cycles']:,}")
        trow.append([str(shp)] + vals)
    lines.extend(md_table(["(M,K,N)"] + [f"w={c.wave_rows}: util% / cycles" for c in WAVE_SWEEP], trow))
    L("")
    ws = S["wave_sweep"]
    L(f"- Longer waves help only when M exceeds the current wave length. They amortize the fixed per-wave cost "
      f"(R preload cycles plus R + n_t − 2 fill/drain cycles) over more rows. For GEMMs with M ≥ 1024, "
      f"capacity-weighted utilization goes from {ws[32]['weighted_M_ge_1024']:.1f}% (w=32) to "
      f"{ws[128]['weighted_M_ge_1024']:.1f}% (w=128) to {ws[1024]['weighted_M_ge_1024']:.1f}% (w=1024).")
    L("- GEMMs with M ≤ w are unchanged, because they already run as one wave per (K,N) tile. Small-batch or "
      "decode-like M = 1–32 shapes gain nothing from longer waves while still paying for the larger buffers.")
    L(f"- Returns diminish while buffer cost grows linearly. Going from 128 to 1024 multiplies both buffer "
      f"requirements by 8 (16,384 → 131,072 words each), while geomean cycles fall to "
      f"{ws[1024]['geomean_cycles_vs_w128']:.3f}× of w=128 across the comparison set. Shorter waves (32, 64) "
      f"cost {ws[32]['geomean_cycles_vs_w128']:.3f}× and {ws[64]['geomean_cycles_vs_w128']:.3f}× cycles.")
    L("")

    # ---------------------------------------------------------------- array size, policies
    L("## 5. Square array sizes under two buffer policies")
    L("")
    L("- **Fixed wave**: wave_rows = 128 for every size. Only the array dimensions change, so buffer "
      "requirements scale with R and C.")
    L(f"- **Fixed buffer**: A-input budget = {A_BUFFER_BUDGET_WORDS:,} words and output budget = "
      f"{OUT_BUFFER_BUDGET_WORDS:,} words, the 128×128/w128 requirement. wave_rows = min(A_budget // R, "
      "out_budget // C), giving 16→1024, 32→512, 64→256, 128→128, and 256→64. A word is one element; no bit "
      "width or double buffering is assumed.")
    L("- Different sizes have different PE counts, so utilization and cycles are both reported. Higher "
      "utilization on a smaller array does **not** imply fewer cycles.")
    L("")
    srows = []
    S["square"] = {}
    for fw, fb in zip(SQUARE_FIXED_WAVE, SQUARE_FIXED_BUFFER):
        a, b = data[fw.name], data[fb.name]
        tot_a, tot_b = sum(r["cycles"] for r in a), sum(r["cycles"] for r in b)
        S["square"][fw.rows] = dict(fixed_wave=dict(config=fw.name, weighted=wtd_u(a), mean=mean_u(a), total_cycles=tot_a),
                                    fixed_buffer=dict(config=fb.name, weighted=wtd_u(b), mean=mean_u(b), total_cycles=tot_b))
        srows.append([f"{fw.rows}×{fw.cols}", f"{fw.pes:,}", f"{wtd_u(a):.2f}", f"{tot_a:,}", fb.wave_rows,
                      f"{wtd_u(b):.2f}", f"{tot_b:,}", f"{tot_b / tot_a:.3f}"])
    lines.extend(md_table(["Array", "PEs", "Fixed-wave weighted util %", "Fixed-wave Σcycles", "Fixed-buffer w",
                           "Fixed-buffer weighted util %", "Fixed-buffer Σcycles", "Σcycles ratio (buf/wave)"], srows))
    L("")
    L("Σcycles is summed over the comparison set, so large GEMMs dominate it. A per-shape breakdown is in "
      "`derived/comparison_all_configs.csv`.")
    L("")
    s = S["square"]
    L(f"- With a **fixed wave**, larger arrays lower utilization (16×16: {s[16]['fixed_wave']['weighted']:.1f}% "
      f"down to 256×256: {s[256]['fixed_wave']['weighted']:.1f}% weighted) but cut total cycles, because they have "
      "more PEs. Per-wave fixed costs (R preload, R + n_t fill/drain) grow with array size while the wave length "
      "stays at 128.")
    L(f"- With a **fixed buffer**, small arrays get longer waves and amortize better (16×16: "
      f"{s[16]['fixed_buffer']['weighted']:.1f}%). The 256×256 array gets w = 64 and loses more "
      f"({s[256]['fixed_buffer']['weighted']:.1f}%). So the policy changes how the sizes rank on utilization, and "
      "a size comparison is only meaningful with its buffer policy stated.")
    L("")

    # ---------------------------------------------------------------- equal PE
    L("## 6. Equal-PE rectangular arrays (16,384 PEs): 64×256, 128×128, 256×64")
    L("")
    L("Notation is rows×cols. Rows hold K and columns hold N. With equal PE counts, the ordering by cycles and "
      "the ordering by utilization are identical, so the faster array is the better-utilized one.")
    L("")
    S["equal_pe"] = {}
    eq_rows_out = []
    for policy, cfgs in (("fixed_wave", RECT_FIXED_WAVE), ("fixed_buffer", RECT_FIXED_BUFFER)):
        tables = {c.name: {(r["M"], r["K"], r["N"]): r for r in data[c.name]} for c in cfgs}
        wins = {c.name: 0 for c in cfgs}
        ties = 0
        by_cat = {}
        for shp in tables[cfgs[0].name]:
            cyc = {c.name: tables[c.name][shp]["cycles"] for c in cfgs}
            low = min(cyc.values())
            winners = [n for n, v in cyc.items() if v == low]
            if len(winners) > 1:
                ties += 1
            else:
                wins[winners[0]] += 1
            for cat in cats(tables[cfgs[0].name][shp]):
                if cat.startswith("cmp_"):
                    by_cat.setdefault(cat, {}).setdefault("tie" if len(winners) > 1 else winners[0], 0)
                    by_cat[cat]["tie" if len(winners) > 1 else winners[0]] += 1
            eq_rows_out.append(dict(policy=policy, M=shp[0], K=shp[1], N=shp[2],
                                    **{f"cycles_{c.rows}x{c.cols}": cyc[c.name] for c in cfgs},
                                    **{f"util_{c.rows}x{c.cols}": tables[c.name][shp]["mac_utilization"] for c in cfgs},
                                    winner="tie:" + "|".join(winners) if len(winners) > 1 else winners[0]))
        S["equal_pe"][policy] = dict(configs=[c.name for c in cfgs], wins=wins, ties=ties,
                                     weighted={c.name: wtd_u(data[c.name]) for c in cfgs},
                                     total_cycles={c.name: sum(r["cycles"] for r in data[c.name]) for c in cfgs},
                                     by_category=by_cat)
        L(f"**{policy.replace('_', ' ')}** ({', '.join(c.name for c in cfgs)})")
        L("")
        rows_tab = []
        for c in cfgs:
            rows_tab.append([c.name, f"{c.a_buffer_words:,}", f"{c.out_buffer_words:,}", f"{wtd_u(data[c.name]):.2f}",
                             f"{S['equal_pe'][policy]['total_cycles'][c.name]:,}", wins[c.name]])
        lines.extend(md_table(["Config", "A buf words", "Out buf words", "Weighted util %", "Σcycles", "Sole wins"],
                              rows_tab))
        L(f"Ties (identical cycles): {ties}.")
        L("")
        cat_tab = []
        for cat, d in sorted(by_cat.items()):
            cat_tab.append([cat] + [d.get(c.name, 0) for c in cfgs] + [d.get("tie", 0)])
        lines.extend(md_table(["Comparison category"] + [c.name for c in cfgs] + ["tie"], cat_tab))
        L("")
    write_csv(OUT / "derived" / "equal_pe_winners.csv", eq_rows_out)
    eqk = {(r["policy"], r["M"], r["K"], r["N"]): r for r in eq_rows_out}

    def ex(policy, shp):
        r = eqk[(policy, *shp)]
        return (f"{shp}: {r['cycles_64x256']:,} / {r['cycles_128x128']:,} / {r['cycles_256x64']:,} cycles "
                "(64×256 / 128×128 / 256×64)")
    tie_kinds = {}
    for r in eq_rows_out:
        if r["winner"].startswith("tie:"):
            names = r["winner"][4:].replace("_w128", "").replace("_w64", "")
            tie_kinds.setdefault(r["policy"], {}).setdefault(names, 0)
            tie_kinds[r["policy"]][names] += 1
    S["equal_pe"]["tie_breakdown"] = tie_kinds
    L("Per-shape winners are in `derived/equal_pe_winners.csv`. Tie breakdown (which arrays share the minimum): "
      + "; ".join(f"{p}: " + ", ".join(f"{k} ×{v}" for k, v in d.items()) for p, d in tie_kinds.items()) + ".")
    L("")
    L("Measured patterns (fixed-wave policy unless noted):")
    L("")
    L("- **The mechanism is the per-wave fixed cost.** The model's measured wave length grows with R twice "
      "(R preload clocks, then drain through all R rows) but with n_t only once. Rows are therefore the "
      "expensive dimension. 64×256 and 128×128 have the same 2R + C (384), so they **tie on every GEMM whose K "
      "and N are multiples of 256**. That covers all M-axis sweep points and all LLaMA-like projections. "
      "256×64 has 2R + C = 576 and is slower on those shapes. Example: " + ex("fixed_wave", (2048, 256, 256))
      + ".")
    L("- **64×256 (few rows, many columns) wins when K is small or has a tail.** Examples: "
      + ex("fixed_wave", (256, 64, 256)) + "; " + ex("fixed_wave", (3136, 64, 256)) + "; "
      + ex("fixed_wave", (129, 129, 129)) + ". It also wins tiny GEMMs such as (16,16,16), because preload "
      "and drain are only 64 deep.")
    L("- **256×64 (many rows, few columns) wins only when N ≤ 64 and K > 128.** There it needs a single "
      "N tile, and its 256-deep tiles save K tiles compared with 128 rows. Examples: " + ex("fixed_wave", (2048, 1024, 8)) + "; "
      + ex("fixed_wave", (12544, 147, 64)) + "; " + ex("fixed_wave", (256, 256, 32))
      + ". With K = 128 and small N it loses, because half its rows idle: " + ex("fixed_wave", (1024, 128, 16)) + ".")
    L("- **128×128 wins when N is between 65 and 128,** or when K and N are moderate and not aligned to "
      "256. Examples: " + ex("fixed_wave", (256, 256, 128)) + "; " + ex("fixed_wave", (784, 1152, 128))
      + "; " + ex("fixed_wave", (2048, 1024, 128)) + ".")
    fb = S["equal_pe"]["fixed_buffer"]["wins"]
    L(f"- **Fixed-buffer policy:** both rectangles drop to w = 64, because their long side sets one buffer "
      f"requirement. Twice as many waves then pay the fixed cost. 128×128 takes {fb['128x128_w128']} sole "
      f"wins, 64×256 takes {fb['64x256_w64']}, and 256×64 takes {fb['256x64_w64']}. 64×256's remaining wins are all "
      "small-K shapes (K ≤ 77) plus the all-tail (129,129,129): " + ex("fixed_buffer", (256, 64, 256)) + ".")
    L("- No equal-PE shape wins everywhere, and the ranking depends on the buffer policy. These are single-GEMM, "
      "serial, monolithic-array results. They are not evidence for or against splitting one array into "
      "concurrent subarrays.")
    L("")

    # ---------------------------------------------------------------- scheduler candidates
    L("## 7. Candidate inputs for a future scheduler (not implemented; no thresholds claimed)")
    L("")
    L("These are measurable quantities that separated good cases from bad ones. They are candidate features "
      "for evaluation, not decision rules.")
    L("")
    L("- **Spatial occupancy per wave:** k_t/R and n_t/C, including the tails `k_tail` and `n_tail`. Spatial "
      "waste depends on these and not on M.")
    L("- **Stream length per wave vs. fixed per-wave cost:** m_t compared with R (preload) and R + n_t − 2 "
      "(fill/drain). Small m_t, including an M tail just past a multiple of wave_rows, is the temporal-waste "
      "pattern.")
    L("- **Tail classes:** a 1-wide or narrow N tail, a 1-deep or shallow K tail, and a short M tail have different "
      "mechanisms (columns, rows, amortization) and different costs.")
    L("- **K/N aspect ratio:** this decides which equal-PE rectangle fits best.")
    L("- **Buffer budget:** this sets the feasible wave length, and so how much M can amortize per wave.")
    L("- **Number of waves and the fraction that are tails:** this shows whether a mode change would affect "
      "most of the runtime or only a tail.")
    L("")
    L("None of these establish that reconfiguring would help. Reconfiguration cost, subarray concurrency, and "
      "memory service are not modeled (see §8).")
    L("")

    # ---------------------------------------------------------------- limitations
    L("## 8. Simulator assumptions that limit these conclusions")
    L("")
    L("- **Ideal memory service:** A, B, and outputs are always available at the array edge. There is no DRAM "
      "latency or bandwidth limit and no SRAM bank conflicts. Buffer sizes are requirements, not simulated. "
      "Boundary word counts are not DRAM traffic.")
    L("- **Serial waves:** there is no double-buffered weight preload and no overlap of one wave's drain with "
      "the next wave's preload or fill. This is a large part of the baseline's ceiling. An overlapped design "
      "would be faster and would rank configurations differently, especially for large arrays and small M.")
    L("- **Weights are reloaded every wave.** Weights are not retained across M waves of the same (K,N) tile.")
    L("- **No reconfiguration cost** is modeled, because no reconfigurable hardware exists in the model. Each "
      "configuration here is a separate fixed array.")
    L("- **No subarray concurrency:** each array runs one wave at a time. Equal-PE comparisons are between "
      "monolithic arrays, not partitioned ones running independent GEMMs side by side.")
    L("- **Outputs always drain through the full array height.** A short K tile does not exit early.")
    L("- Dense shape-only execution: no sparsity, no precision-dependent timing, no clock frequency. All "
      "latencies are in cycles.")
    L("- Illustrative DNN/LLM shapes are not traces. Category means depend on which shapes were chosen.")
    L("")

    # ---------------------------------------------------------------- outputs
    L("## 9. Files")
    L("")
    L("- `csv/gemm_<config>.csv`: one row per (GEMM, config), with direct counters and derived metrics.")
    L("- `derived/comparison_all_configs.csv`: the comparison set across all configs, in long form. "
      "`derived/equal_pe_winners.csv` holds the equal-PE winners.")
    L("- `waves/<config>.jsonl`: raw per-wave simulator summaries and per-PE MAC counts "
      "(base64(zlib(uint32 little-endian, row-major R·C))). `waves/<config>.identity.json` binds each cache to "
      "the simulator hash and config.")
    L("- `traces/`: cycle-by-cycle JSONL traces and per-PE count maps (`.npy`) for representative cases. "
      "`traces_index.json` lists them.")
    L("- `validation/`: the precheck and the full validation report. `manifest.json` holds hashes and "
      "configuration. `plots/`: figures.")
    L("")
    (OUT / "analysis.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (OUT / "summary.json").write_text(json.dumps(S, indent=2) + "\n")
    print(json.dumps({k: S[k] for k in ("status", "configurations", "unique_gemm_shapes", "gemm_config_rows")}, indent=2))
    return S


if __name__ == "__main__":
    analyze()
