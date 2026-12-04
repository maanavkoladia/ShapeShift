"""Run the same Vivado clock-period sweep on the fixed and configurable designs.

    python3 rtl/vivado/sweep.py --part xc7a100tcsg324-1 --periods 10 8 6 5 4.5 4
    python3 rtl/vivado/sweep.py --part xc7z020clg400-1 --vivado /opt/Xilinx/Vivado/2024.2/bin/vivado

Each run writes reports to rtl/vivado/runs/<part>/<design>_<period>ns/ (ignored by
git). The table and JSON go to rtl/vivado/runs/<part>/sweep.{md,json}. Results
are post-route out-of-context numbers for the registered harness ss_synth_top.
"""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def classify(cells):
    """Name-based label for what the worst setup path crosses."""
    text = " ".join(cells)
    tags = []
    if "mode_q" in text:
        tags.append("mode routing")
    if any(k in text for k in ("res_ready", "out_taken", "in_stall", "lane", "crcv")):
        tags.append("stall/handshake")
    if any(k in text for k in ("a_mem", "b_mem", "ai_d", "wi")):
        tags.append("operand steering")
    if any(k in text for k in ("u_pe", "p_q", "prod", "DSP")):
        tags.append("compute")
    return ", ".join(tags) or "other"


def read_summary(path):
    out = {}
    for line in path.read_text().splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            out[k] = v
    for k in ("wns_ns", "whs_ns", "tns_ns", "period_ns", "crit_datapath_ns"):
        if k in out:
            out[k] = float(out[k])
    for k in ("lut", "lutram", "ff", "dsp", "bram", "carry", "unconstrained_paths", "crit_levels"):
        if k in out:
            out[k] = int(out[k])
    out["crit_class"] = classify(out.get("crit_cells", "").split())
    out["met"] = out.get("wns_ns", -1) >= 0 and out.get("whs_ns", -1) >= 0
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--part", required=True)
    p.add_argument("--periods", type=float, nargs="+", default=[10, 8, 6, 5, 4.5, 4, 3.5])
    p.add_argument("--designs", nargs="+", default=["fixed", "config"])
    p.add_argument("--vivado", default=shutil.which("vivado") or "vivado")
    args = p.parse_args()
    root = HERE / "runs" / args.part
    rows = []
    for design in args.designs:
        for period in args.periods:
            out = root / f"{design}_{period:g}ns"
            cmd = [args.vivado, "-mode", "batch", "-nojournal", "-log", str(out / "vivado.log"),
                   "-source", str(HERE / "build.tcl"), "-tclargs", design, args.part,
                   f"{period:g}", str(out)]
            out.mkdir(parents=True, exist_ok=True)
            print("+", " ".join(cmd), flush=True)
            rc = subprocess.run(cmd).returncode
            summ = out / "summary.txt"
            if rc != 0 or not summ.exists():
                rows.append(dict(design=design, period_ns=period, error=f"vivado exit {rc}"))
                continue
            rows.append(read_summary(summ))
    best = {}
    for d in args.designs:
        met = [r["period_ns"] for r in rows if r.get("design") == d and r.get("met")]
        best[d] = min(met) if met else None
    (root / "sweep.json").write_text(json.dumps(dict(part=args.part, runs=rows,
                                                     fastest_met_period_ns=best), indent=1))
    lines = ["| design | period ns | WNS ns | WHS ns | met | LUT | LUTRAM | FF | DSP | BRAM | "
             "unconstrained | critical path |", "|" + "---|" * 12]
    for r in rows:
        if "error" in r:
            lines.append(f"| {r['design']} | {r['period_ns']:g} | {r['error']} |" + " |" * 9)
            continue
        lines.append(f"| {r['design']} | {r['period_ns']:g} | {r['wns_ns']:.3f} | {r['whs_ns']:.3f} | "
                     f"{'yes' if r['met'] else 'no'} | {r['lut']} | {r['lutram']} | {r['ff']} | "
                     f"{r['dsp']} | {r['bram']} | {r['unconstrained_paths']} | {r['crit_class']} "
                     f"({r['crit_levels']} levels) |")
    tool = next((r["tool"] for r in rows if "tool" in r), "unknown")
    lines.append("")
    lines.append(f"Tool {tool}, part {args.part}. Fastest tested period meeting setup and hold: "
                 + ", ".join(f"{d} {v:g} ns" if v else f"{d} none" for d, v in best.items()))
    (root / "sweep.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    sys.exit(0 if all(r.get("tool") for r in rows) else 1)


if __name__ == "__main__":
    main()
