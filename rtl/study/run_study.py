"""ShapeShift RTL operand-delivery study.

Study 1, port sweep: one GEMM per run, timed from the first operand word to
acceptance of the last result. Runs on the fixed array and on every
configurable variant: combined, plus row, column and four-way split with
unicast or multicast operand writes. Sweeps the operand-link rate P (words per
cycle, A and B sharing one link) and the result-sink rate W (words per cycle,
token bucket of 16 words). Every cycle is attributed to load, accept, switch,
compute, output stall or gap.

Study 2, replay: short GEMM sequences under always-combined, always-four-way,
the Python scheduler's choice (its own tile mapping, and the same modes with
the balanced mapping), and an oracle that picks modes from RTL-measured costs.
The same data and port rates apply to every policy, and mode changes happen
between jobs.

Every run is a checked RTL simulation: outputs, per-cycle MAC map and timing
are compared with systolic.Simulator. Results go to results/rtl/.

    python3 rtl/study/run_study.py
"""
import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RTL = HERE.parent
ROOT = RTL.parent
sys.path[:0] = [str(HERE), str(RTL), str(RTL / "tb"), str(ROOT)]
import gen_vectors as gv  # noqa: E402
import run_regression as rr  # noqa: E402
import svgplot  # noqa: E402
from systolic import Gemm  # noqa: E402
from systolic.fabric import Fabric, FabricConfig  # noqa: E402
from systolic.fast_scheduler import optimal_plans_fast  # noqa: E402

OUT = ROOT / "results" / "rtl"
NWR = 16
PLAN = dict(combined="combined", row="split_rows", col="split_cols", four="split_four")
MODE_OF = {v: k for k, v in PLAN.items()}
SHORT = dict(combined="C", row="R", col="K", four="4")
VARIANTS = [  # name, design, mode, multicast
    ("fixed", "fixed", "combined", False),
    ("combined", "config", "combined", False),
    ("row", "config", "row", False), ("row+mc", "config", "row", True),
    ("col", "config", "col", False), ("col+mc", "config", "col", True),
    ("four", "config", "four", False), ("four+mc", "config", "four", True),
]
P_RATES = [0.5, 1, 2, 4, 8, 16]
W_RATES = [1, 2, 4, 8, 16]
SHAPES = {"fixture 8x4x8": (8, 4, 8), "aligned 16x8x8": (16, 8, 8),
          "narrow-N 16x8x2": (16, 8, 2), "short-K 16x2x8": (16, 2, 8)}
SEQUENCES = {
    "mixed": [(16, 8, 8), (16, 8, 2), (16, 2, 8), (13, 5, 7), (8, 4, 8)],
    "decode-like": [(2, 8, 8), (1, 8, 16), (2, 16, 8), (1, 8, 8)],
    "prefill-like": [(32, 8, 8), (32, 8, 16), (32, 16, 8), (24, 4, 12)],
    "alternating": [(16, 2, 8), (4, 8, 4), (16, 2, 8), (4, 8, 4), (16, 2, 8), (4, 8, 4)],
}
SETTINGS = [(2, 8), (8, 8), (1, 2)]  # (operand words/cycle, result words/cycle)
SWITCH = 1  # mode-change latency charged by both schedulers (measured: 1 cycle)
MAPPINGS = ("balanced", "python")
SEGMENTS = ["load", "accept", "switch", "compute", "out_stall", "gap"]


class Batch:
    def __init__(self):
        self.cases = {"fixed": [], "config": []}
        self.hw = {d: dict(mode=gv.MODES["combined"]) for d in self.cases}

    def new(self, design, name):
        c = gv.Case(name, len(self.cases[design]), self.hw[design])
        self.cases[design].append(c)
        return c


def run_batch(batch, tag, bins):
    results = {}
    for d, cases in batch.cases.items():
        if not cases:
            continue
        out = rr.BUILD / "study" / f"{tag}_{d}"
        out.mkdir(parents=True, exist_ok=True)
        stim = [" ".join(map(str, o)) for c in cases for o in c.ops] + ["0"]
        (out / "stim.txt").write_text("\n".join(stim) + "\n")
        (out / "expect.json").write_text(json.dumps(
            dict(design=d, seed=0, cases=[c.to_json() for c in cases])))
        ok = rr.simulate(bins[d], out)
        chk = subprocess.run([sys.executable, str(RTL / "tb" / "check.py"), "--expect",
                              str(out / "expect.json"), "--log", str(out / "sim.log"),
                              "--out", str(out / "results.json")])
        if not ok or chk.returncode:
            sys.exit(f"study batch {tag}/{d} failed its functional checks; see {out}")
        for c in json.loads((out / "results.json").read_text())["cases"]:
            results[(d, c["name"])] = c
    return results


def timed_case(batch, design, name, start_mode, P, W, gemms, info):
    """gemms: list of (mode, a, b, mapping, mcast). Times mark -> last result."""
    c = batch.new(design, name)
    c.ensure_mode(start_mode)
    c.op("mark", 1)
    c.op("ready", 3, W, 0)
    for mode, a, b, mapping, mc in gemms:
        c.run_gemm(mode, a, b, mapping=mapping, mcast=mc, link=P, overlap_mode=True)
    c.info["study"] = info
    return name


def python_costs(shape, P, mcast):
    fab = Fabric(FabricConfig(rows=8, cols=8, a_buffer_words=128, out_buffer_words=256,
                              io_words_per_cycle=P, switch_cycles=0))
    return {plan: fab.run(Gemm(*shape), plan, multicast=mcast)["summary"]["cycles"]
            for plan in PLAN.values()}


def path_cost(costs, path, switch):
    """Plans are geometry names, optionally suffixed with /<mapping>."""
    cur, total = "combined", 0
    for c, plan in zip(costs, path):
        mode = MODE_OF[plan.split("/")[0]]
        total += c[plan] + (switch if mode != cur else 0)
        cur = mode
    return total


# ----------------------------------------------------------------- study 1
def study_ports(bins):
    batch, keys = Batch(), []
    for si, (sname, shape) in enumerate(SHAPES.items()):
        a, b = gv.det_mats(*shape, 20 + si)
        for P in P_RATES:
            for W in W_RATES:
                for vname, design, mode, mc in VARIANTS:
                    name = f"port|{sname}|{vname}|P{P:g}|W{W}"
                    timed_case(batch, design, name, "combined", P, W,
                               [(mode, a, b, "balanced", mc)],
                               dict(kind="port", shape=sname, variant=vname, P=P, W=W))
                    keys.append((design, name, sname, vname, P, W))
    res = run_batch(batch, "ports", bins)
    rows = []
    for design, name, sname, vname, P, W in keys:
        bd = res[(design, name)]["breakdown"]
        rows.append(dict(shape=sname, variant=vname, P=P, W=W, **{
            k: bd[k] for k in ("total", *SEGMENTS, "in_stall", "write_cycles", "source_words",
                               "delivered_words", "mode_changes")}))
    return rows


def analyze_ports(rows):
    idx = {(r["shape"], r["variant"], r["P"], r["W"]): r for r in rows}
    cells, flips = {}, {}
    for sname in SHAPES:
        for cls, names in (("unicast", ["combined", "row", "col", "four"]),
                           ("multicast", ["combined", "row+mc", "col+mc", "four+mc"])):
            grid = {}
            for P in P_RATES:
                for W in W_RATES:
                    fixed = idx[(sname, "fixed", P, W)]["total"]
                    best = min(names, key=lambda v: (idx[(sname, v, P, W)]["total"], v != "combined"))
                    bt = idx[(sname, best, P, W)]["total"]
                    grid[(P, W)] = dict(fixed=fixed, best=best, best_total=bt, ratio=fixed / bt)
            cells[(sname, cls)] = grid
        for vname in ("row", "col", "four", "row+mc", "col+mc", "four+mc"):
            for W in W_RATES:
                win = [P for P in P_RATES
                       if idx[(sname, vname, P, W)]["total"] < idx[(sname, "fixed", P, W)]["total"]]
                flips[(sname, vname, W)] = min(win) if win else None
    return idx, cells, flips


def plot_ports(idx, cells):
    for sname in SHAPES:
        panels = []
        for cls in ("unicast", "multicast"):
            grid = cells[(sname, cls)]
            panels.append((f"best configurable mode, {cls} operand writes",
                           {(P, W): (g["ratio"], f"{SHORT[g['best'].split('+')[0]]}  "
                                     f"{g['fixed']}/{g['best_total']}")
                            for (P, W), g in grid.items()}))
        slug = sname.split()[0]
        svgplot.heatmaps(
            OUT / f"port_flip_{slug}.svg",
            f"Fixed vs configurable, {sname}: fixed cycles / best configurable cycles",
            panels, P_RATES, W_RATES, "operand link P (words/cycle, A+B shared)",
            "result sink W (words/cycle)",
            ["Green: configurable faster; orange: fixed faster. Label: best mode "
             "(C combined, R row, K column, 4 four-way) and fixed/best cycles.",
             "RTL simulation, first operand word to last accepted result; no load/compute overlap.",
             "Every run starts idle in combined mode; mode change overlaps operand loading."])
    for P, W in ((2, 8), (8, 8), (2, 2)):
        groups = []
        for sname in ("fixture 8x4x8", "narrow-N 16x8x2"):
            groups.append((f"{sname}, P={P}, W={W}", [
                (v.replace("combined", "comb"), {s: idx[(sname, v, P, W)][s] for s in SEGMENTS})
                for v, *_ in VARIANTS]))
        svgplot.stacked_bars(OUT / f"port_breakdown_P{P}_W{W}.svg",
                             f"Cycle breakdown, operand link {P} w/c, result sink {W} w/c",
                             groups, SEGMENTS, "cycles",
                             ["+mc: multicast operand writes. RTL simulation; every bar "
                              "is a functionally checked run."])


# ----------------------------------------------------------------- study 2
def study_replay(bins):
    shapes = sorted({s for seq in SEQUENCES.values() for s in seq})
    data = {s: gv.det_mats(*s, 40 + i) for i, s in enumerate(shapes)}
    prof, keys = Batch(), []
    for P, W in SETTINGS:
        for mc in (False, True):
            for s in shapes:
                for mode in PLAN:
                    for mp in MAPPINGS:
                        name = f"prof|{s}|{mode}|{mp}|P{P}|W{W}|mc{int(mc)}"
                        timed_case(prof, "config", name, mode, P, W,
                                   [(mode, *data[s], mp, mc)], dict(kind="profile"))
                        keys.append((name, s, mode, mp, P, W, mc))
    pres = run_batch(prof, "profile", bins)
    rtl_cost = {(s, mode, mp, P, W, mc): pres[("config", n)]["breakdown"]["total"]
                for n, s, mode, mp, P, W, mc in keys}
    batch, runs = Batch(), []
    for seq_name, seq in SEQUENCES.items():
        for P, W in SETTINGS:
            for mc in (False, True):
                py = [python_costs(s, P, mc) for s in seq]
                # RTL-measured cost of every (geometry, mapping) for each GEMM.
                rc = [{f"{PLAN[m]}/{mp}": rtl_cost[(s, m, mp, P, W, mc)]
                       for m in PLAN for mp in MAPPINGS} for s in seq]
                py_path = optimal_plans_fast(py, SWITCH, "combined")
                or_path = optimal_plans_fast(rc, SWITCH, "combined")
                policies = {
                    "always_combined": ["combined/balanced"] * len(seq),
                    "always_four": ["split_four/balanced"] * len(seq),
                    "python_selected": [f"{p}/python" for p in py_path],
                    "python_modes_balanced": [f"{p}/balanced" for p in py_path],
                    "rtl_oracle": list(or_path),
                }
                for pol, path in policies.items():
                    name = f"replay|{seq_name}|P{P}|W{W}|mc{int(mc)}|{pol}"
                    gemms = [(MODE_OF[p.split("/")[0]], *data[s], p.split("/")[1], mc)
                             for p, s in zip(path, seq)]
                    timed_case(batch, "config", name, "combined", P, W, gemms, dict(kind="replay"))
                    geo = [p.split("/")[0] for p in path]
                    runs.append(dict(design="config", name=name, seq=seq_name, P=P, W=W, mcast=mc,
                                     policy=pol, modes="".join(SHORT[MODE_OF[g]] for g in geo),
                                     mappings="".join(p.split("/")[1][0] for p in path),
                                     python_predicted=path_cost(py, geo, SWITCH),
                                     rtl_predicted=path_cost(rc, path, SWITCH)))
                if not mc:
                    name = f"replay|{seq_name}|P{P}|W{W}|fixed"
                    timed_case(batch, "fixed", name, "combined", P, W,
                               [("combined", *data[s], "balanced", False) for s in seq],
                               dict(kind="replay"))
                    runs.append(dict(design="fixed", name=name, seq=seq_name, P=P, W=W, mcast=False,
                                     policy="fixed", modes="C" * len(seq), mappings="b" * len(seq),
                                     python_predicted=path_cost(py, ["combined"] * len(seq), SWITCH),
                                     rtl_predicted=path_cost(rc, ["combined/balanced"] * len(seq),
                                                             SWITCH)))
    res = run_batch(batch, "replay", bins)
    for r in runs:
        bd = res[(r["design"], r["name"])]["breakdown"]
        r.update({k: bd[k] for k in ("total", *SEGMENTS, "mode_changes", "source_words",
                                     "delivered_words")})
        del r["name"]
    return runs, rtl_cost


def plot_replay(runs):
    colors = dict(always_combined="#9c9c9c", always_four="#e15759", python_selected="#4e79a7",
                  python_modes_balanced="#76b7b2", rtl_oracle="#59a14f")
    for mc in (False, True):
        groups = []
        for seq in SEQUENCES:
            for P, W in SETTINGS:
                fixed = next(r["total"] for r in runs if r["policy"] == "fixed"
                             and r["seq"] == seq and (r["P"], r["W"]) == (P, W))
                vals = {r["policy"]: fixed / r["total"] for r in runs
                        if r["seq"] == seq and (r["P"], r["W"]) == (P, W)
                        and r["mcast"] == mc and r["policy"] != "fixed"}
                groups.append((f"{seq[:5]} {P}/{W}", vals))
        svgplot.grouped_bars(
            OUT / f"replay_{'multicast' if mc else 'unicast'}.svg",
            f"Sequence replay, {'multicast' if mc else 'unicast'} operand writes: "
            "speedup over fixed 8x8", groups, list(colors), colors, "fixed cycles / policy cycles",
            ref=1.0, note=["Group label: sequence, operand words/cycle / result words/cycle. "
                           "Dashed line: fixed array.",
                           "RTL simulation of whole sequences, including mode changes between jobs."])


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--skip-replay", action="store_true")
    args = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    exe, env = rr.find_verilator()
    env["CXX"] = rr.find_cxx()
    bins = {d: rr.build_tb(d, f"study_bin_{d}", exe, env, nwr=NWR) for d in ("fixed", "config")}
    rows = study_ports(bins)
    write_csv(OUT / "port_sweep.csv", rows)
    idx, cells, flips = analyze_ports(rows)
    plot_ports(idx, cells)
    summary = dict(
        port_flip_min_P={f"{s}|{v}|W{W}": P for (s, v, W), P in flips.items()},
        port_best={f"{s}|{cls}|P{P:g}|W{W}": g for (s, cls), grid in cells.items()
                   for (P, W), g in grid.items()})
    if not args.skip_replay:
        runs, rtl_cost = study_replay(bins)
        write_csv(OUT / "replay.csv", runs)
        plot_replay(runs)
        summary["replay"] = runs
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(f"study done: {len(rows)} port runs -> {OUT}")


if __name__ == "__main__":
    main()
