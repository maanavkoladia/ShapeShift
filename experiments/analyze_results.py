"""Analyze measured CSV values; no external network/workload claims."""
import csv
import json
import math
from pathlib import Path
import statistics
import sys

FLOATS = {"mac_utilization","execution_mac_utilization","mean_active_pes",
          "mean_idle_pes","cycles_per_mac"}
TEXT = {"categories","labels","measurement_method"}


def read_rows(path):
    with Path(path).open(newline="",encoding="utf-8") as handle:
        return [{k:(v if k in TEXT else float(v) if k in FLOATS else int(v))
                 for k,v in row.items()} for row in csv.DictReader(handle)]


def category(rows,name):
    return [r for r in rows if name in r["categories"].split(";")]


def mean_util(rows):
    return 100*statistics.mean(r["mac_utilization"] for r in rows)


def corr(x,y):
    mx,my = statistics.mean(x),statistics.mean(y)
    denom = math.sqrt(sum((v-mx)**2 for v in x)*sum((v-my)**2 for v in y))
    return sum((a-mx)*(b-my) for a,b in zip(x,y))/denom if denom else float("nan")


def analyze(path):
    path = Path(path)
    rows = read_rows(path)
    lookup = {(r["M"],r["K"],r["N"]):r for r in rows}
    if len(lookup) != len(rows):
        raise RuntimeError("Duplicate GEMMs in CSV")
    ranked = sorted(rows,key=lambda r:(r["mac_utilization"],r["M"],r["K"],r["N"]))
    best = sorted(rows,key=lambda r:(-r["mac_utilization"],r["M"],r["K"],r["N"]))
    weighted = 100*sum(r["useful_macs"] for r in rows)/sum(r["available_pe_cycles"] for r in rows)
    core = [r for r in rows if any(c in r["categories"].split(";")
                                 for c in ["square","skinny","wide","irregular","realistic"])]
    categories = ["square","skinny","wide","irregular","realistic"]
    lines = ["# Fixed 64 x 64 GEMM characterization", "",
        "## Method and provenance", "",
        "The unchanged `systolic/model.py` is the source of truth. C[M,N] = A[M,K] B[K,N]. "
        "K maps to physical rows, N to columns, and M streams through time in waves of at most 128. "
        "Preloading and execution are serial; all physical rows remain in the output path. "
        "The main utilization is useful MACs / (4096 * total cycles), including preload.", "",
        "Every distinct independent wave was run cycle by cycle through the original simulator. "
        "Identical shape-only waves reuse recorded simulator results. GEMM counters sum those measurements "
        "using the original N/M/K tiling order; final-output counts use only the final K tile. "
        "No analytical cycle approximation was substituted. Full uncached GEMMs were checked against "
        "composed counters, both utilization definitions, and all 4096 PE counts; see composition_validation.json. "
        "`--direct` disables memoization. Numerical correctness was separately checked by verify_model.py.", "",
        "The manifest records the simulator/experiment hashes. measured_waves.jsonl preserves raw simulator "
        "summaries and compressed per-PE counters (base64, zlib, 4096 little-endian uint64 values). "
        "All CSV latency fields are cycle counts; no clock rate, DRAM latency, or physical timing is inferred.", "",
        "## Coverage and overall statistics", "",
        f"- Unique GEMMs: **{len(rows):,}**; duplicate cases: **0**.",
        f"- Dense boundary grid: **{len(category(rows,'boundary')):,}** rows; all M,N=1..128 at K=64,256,768.",
        f"- Unweighted mean utilization (each unique GEMM once): **{mean_util(rows):.4f}%**.",
        f"- Capacity-cycle-weighted utilization (sum MACs / sum capacity): **{weighted:.4f}%**.",
        f"- Mean over the {len(core):,} unique category-study GEMMs: **{mean_util(core):.4f}%**.",
        f"- Minimum: **{100*ranked[0]['mac_utilization']:.6f}%**; maximum: **{100*best[0]['mac_utilization']:.6f}%**.",
        "- Overall means describe this experiment design, not the distribution of production workloads. "
        "The dense boundary grid dominates the unweighted overall mean.", ""]

    def table(title, subset):
        lines.extend([f"## {title}", "", "| M | K | N | Utilization % | Total cycles | Execution cycles | MACs |",
                      "|---:|---:|---:|---:|---:|---:|---:|"])
        for r in subset:
            lines.append(f"| {r['M']} | {r['K']} | {r['N']} | {100*r['mac_utilization']:.6f} | "
                         f"{r['cycles']} | {r['execution_cycles']} | {r['useful_macs']} |")
        lines.append("")
    table("Five lowest-utilization GEMMs",ranked[:5])
    table("Five highest-utilization GEMMs",best[:5])
    lines.extend(["Ties are sorted by M, K, N; the five listed best cases are not necessarily unique optima.","",
                  "## Shape categories", "", "| Category | Cases | Mean % | Min % | Max % |",
                  "|---|---:|---:|---:|---:|"])
    for name in categories:
        subset = category(rows,name)
        lines.append(f"| {name} | {len(subset)} | {mean_util(subset):.4f} | "
                     f"{100*min(r['mac_utilization'] for r in subset):.4f} | "
                     f"{100*max(r['mac_utilization'] for r in subset):.4f} |")
    lines.extend(["", "Categories are nonexclusive metadata on deduplicated rows. Category means are unweighted "
                  "and depend on the chosen shapes. Skinny/wide cases are matched transposes; other category "
                  "averages alone do not establish a causal shape advantage.", ""])
    table("N boundaries with M=128, K=64",[lookup[128,64,n] for n in
          [63,64,65,127,128,129,191,192,193,255,256,257]])
    table("M boundaries with K=N=64",[lookup[m,64,64] for m in
          [63,64,65,127,128,129,191,192,193,255,256,257]])
    table("K boundaries with M=128, N=64",[lookup[128,k,64] for k in
          [31,32,33,63,64,65,127,128,129,191,192,193,255,256,257]])

    def u(m,k,n):
        return 100*lookup[m,k,n]["mac_utilization"]
    skinny,wide = category(rows,"skinny"),category(rows,"wide")
    matches = [(r,lookup[r['N'],r['K'],r['M']]) for r in skinny]
    better = sum(a['mac_utilization'] > b['mac_utilization'] for a,b in matches)
    small = [r for r in category(rows,"boundary") if r['M']<=16 and r['N']<=16]
    grid_diff = max(abs(lookup[m,64,n]['mac_utilization']-lookup[m,768,n]['mac_utilization'])
                    for m in range(1,129) for n in range(1,129))
    lines.extend(["## Findings and interpretation", "",
        f"1. **N=64 is a real spatial boundary.** At M=128,K=64, N=64 to 65 changes utilization "
        f"from {u(128,64,64):.3f}% to {u(128,64,65):.3f}% "
        f"({u(128,64,65)-u(128,64,64):+.3f} percentage points). "
        "The extra column creates another serial wave whose one-column tail still pays loading and drain costs. "
        "The N-boundary table shows this recurring at larger multiples, with a diminishing relative tail penalty.", "",
        f"2. **M=64 is not a tiling boundary here.** With K=N=64, M=63/64/65 gives "
        f"{u(63,64,64):.3f}% / {u(64,64,64):.3f}% / {u(65,64,64):.3f}%. "
        f"The first M-wave boundary is 128 to 129: {u(128,64,64):.3f}% to {u(129,64,64):.3f}%. "
        "M controls stream length and overhead amortization; it is not the number of occupied PE rows.", "",
        f"3. **K needs explicit scheduling attention.** For M=128,N=64, K=64 to 65 changes "
        f"utilization from {u(128,64,64):.3f}% to {u(128,65,64):.3f}%. "
        "K tails leave physical rows without useful MACs while sums still traverse the full array height.", "",
        f"4. **Small/skinny/wide mean different things under stationary RHS.** The M,N<=16 boundary "
        f"subset averages {mean_util(small):.3f}%. Skinny cases average {mean_util(skinny):.3f}%; "
        f"wide cases average {mean_util(wide):.3f}%. Skinny utilization exceeds its matched wide transpose "
        f"in {better}/{len(matches)} pairs. A large M cannot compensate for very small N; small M "
        "also repeats poorly amortized fill/drain across wide N tiles. Square shape alone is not a reliable rule.", "",
        f"5. **Increasing full K tiles does not improve utilization in this model.** The largest absolute "
        f"utilization difference between the K=64 and K=768 boundary surfaces is {grid_diff:.3g} "
        "(fractional units). Full K tiles repeat identical serial work, scaling MACs and cycles together. "
        "All three heatmap panels may therefore look identical; this is a measured outcome, not duplicated data.", "",
        f"6. **Even the best measured case reaches only {100*best[0]['mac_utilization']:.3f}% overall.** "
        "The model reloads weights each wave, caps M at 128 per wave, and does not overlap loading or drain. "
        "A high-utilization dense block still has overhead. This is a scheduling/buffering assumption of the "
        "baseline, not a universal ceiling for commercial 64x64 arrays.", "",
        "## Cycles versus utilization", "",
        f"Pearson correlation across these cases: utilization versus total cycles = "
        f"{corr([r['mac_utilization'] for r in rows],[r['cycles'] for r in rows]):.4f}; "
        f"versus log10(total cycles) = {corr([r['mac_utilization'] for r in rows],[math.log10(r['cycles']) for r in rows]):.4f}. "
        "These are descriptive statistics, not a causal latency comparison: larger GEMMs do more work. "
        "At fixed MAC count, higher utilization necessarily implies fewer cycles by the metric definition. "
        "The cycles/MAC panel is the exact identity 1/(4096*utilization), so it is not independent evidence. "
        "The scatter includes execution-cycle and end-to-end-cycle views.", "",
        "## Candidate rules to evaluate later (not a scheduler)", "",
        "- Use **active K depth and N width**, not M and N alone, to identify spatially underfilled waves. "
        "K<=32 and/or N<=32, including remainder tiles, are candidates for smaller subarrays.",
        "- Treat **small M waves** as an overhead-amortization problem. Consider packing independent work "
        "or overlapping waves, subject to real buffer and bandwidth constraints.",
        "- Separate full interior tiles from tails. Small K/N remainders after multiples of 64 merit "
        "special handling; an M remainder after a multiple of 128 is a distinct temporal-tail case.",
        "- Aligned K/N tiles with sufficiently long M streams are candidates to retain the large-array mode. "
        "The data does not prove that switching modes would improve their latency.",
        "- Measure equal-total-PE split modes, memory traffic, and scheduling overhead before setting "
        "thresholds. A single 32x32 array has one quarter of the PEs: higher utilization alone does not "
        "prove faster execution. Neither split-mode speedups nor a 32x32 preference were measured here.", "",
        "## Limitations", "",
        "Dense integer shape-only execution; no sparsity skips, finite memory bandwidth, bank conflicts, "
        "reconfiguration costs, numerical format timing, or inter-wave overlap. DNN cases are labeled "
        "representative shapes, not exact network implementations. These findings characterize only "
        "the existing fixed model and its documented buffer/schedule assumptions.", ""])
    audit_path = path.parent/"dataset_validation.json"
    if audit_path.exists():
        audit = json.loads(audit_path.read_text())
        lines.extend(["## Additional dataset verification", "",
            f"Coverage, invariants, and raw per-PE counter integrity passed for {audit['dataset_rows']:,} "
            f"CSV rows and {audit['stored_wave_records']:,} stored wave records. "
            "The stored records include extra validation-only wave shapes.", ""])
        for check in audit['direct_dnn_checks']:
            lines.append(f"- Direct uncached GEMM {tuple(check['MKN'])}: {check['cycles']:,} cycles; "
                         "all counters and all 4096 PE counts match the cached result.")
        lines.append("")
    output = path.parent/"analysis.md"
    output.write_text("\n".join(lines),encoding="utf-8")
    summary = {"gemms":len(rows),"mean_utilization_percent":mean_util(rows),
               "capacity_weighted_utilization_percent":weighted,
               "worst_five":[{k:r[k] for k in ['M','K','N','mac_utilization','cycles']} for r in ranked[:5]],
               "best_five":[{k:r[k] for k in ['M','K','N','mac_utilization','cycles']} for r in best[:5]]}
    (path.parent/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary,indent=2),flush=True)
    return summary


if __name__ == "__main__":
    analyze(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parents[1]/"results/baseline64/gemm_utilization_64x64.csv")
