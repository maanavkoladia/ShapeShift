"""ShapeShift RTL regression: model audit, vector generation, Verilator build,
simulation, and model comparison for the fixed and configurable designs.

    python3 rtl/run_regression.py            # both designs
    python3 rtl/run_regression.py --design config --random 100 --seed 7

Exits non-zero on any output, timing, or protocol mismatch.
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

RTL = Path(__file__).resolve().parent
ROOT = RTL.parent
BUILD = RTL / "build"
SRCS = [RTL / "src" / f for f in ("ss_pkg.sv", "ss_pe.sv", "ss_block.sv", "ss_fabric.sv",
                                  "ss_fixed8x8.sv", "ss_config64.sv")] + [RTL / "tb" / "tb_ss.sv"]


def run(cmd, **kw):
    print("+", " ".join(str(c) for c in cmd), flush=True)
    return subprocess.run([str(c) for c in cmd], check=True, **kw)


def find_verilator():
    env = dict(os.environ)
    exe = env.get("VERILATOR") or shutil.which("verilator")
    tools = Path(env.get("SHAPESHIFT_TOOLS", Path.home() / ".cache" / "shapeshift-tools"))
    local = tools / "verilator" / "usr"
    if not exe and (local / "bin" / "verilator").exists():
        exe = str(local / "bin" / "verilator")
        env["VERILATOR_ROOT"] = str(local / "share" / "verilator")
    if not exe:
        sys.exit("Verilator not found. Install it, set $VERILATOR, or run rtl/scripts/fetch_tools.sh")
    return exe, env


def find_cxx():
    """Verilator --timing needs C++20 coroutines (g++ >= 10)."""
    for cxx in [os.environ.get("CXX"), "g++", "g++-14", "g++-13", "g++-12", "g++-11", "g++-10",
                "clang++"]:
        if not cxx or not shutil.which(cxx):
            continue
        out = subprocess.run([cxx, "-dumpversion"], capture_output=True, text=True).stdout
        major = int(re.match(r"\d+", out).group()) if re.match(r"\d+", out) else 0
        if "clang" in cxx or major >= 10:
            return cxx
    sys.exit("No C++ compiler with coroutine support (g++ >= 10) found")


def build_tb(design, tag, exe, env, nwr=1):
    """Build tb_ss for one design; returns the simulator binary path.

    GNU Make cannot build in a path with spaces, so sources and objects are
    staged in a space-free directory when needed.
    """
    out = BUILD / tag
    stage = out if " " not in str(out) else Path(tempfile.gettempdir()) / \
        f"shapeshift-rtl-{os.getuid()}" / tag
    stage.mkdir(parents=True, exist_ok=True)
    for s in SRCS:
        shutil.copy2(s, stage / s.name)
    run([exe, "--binary", "--timing", "--timescale", "1ns/1ps", "-j", str(os.cpu_count() or 4),
         "-O2", "-Wno-fatal", "-Wno-MULTIDRIVEN", "-Wno-UNUSEDSIGNAL", "-Wno-UNUSEDPARAM",
         "--top-module", "tb_ss", f"-GCONFIGURABLE={1 if design == 'config' else 0}",
         f"-GNWR={nwr}", "-Mdir", "obj", "-o", "Vtb_ss", "-MAKEFLAGS", f"CXX={env['CXX']}",
         *[s.name for s in SRCS]],
        env=env, cwd=stage, stdout=subprocess.DEVNULL)
    return stage / "obj" / "Vtb_ss"


def simulate(binary, out):
    """Run one stimulus directory (stim.txt -> sim.log); returns True on clean exit."""
    sim = subprocess.run([str(binary), f"+stim={out / 'stim.txt'}", f"+log={out / 'sim.log'}"],
                         capture_output=True, text=True)
    (out / "sim.stdout").write_text(sim.stdout + sim.stderr)
    print(sim.stdout.strip().splitlines()[-1] if sim.stdout.strip() else "(no output)")
    if sim.returncode != 0:
        print(sim.stdout[-2000:], sim.stderr[-2000:])
    return sim.returncode == 0


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--design", choices=["fixed", "config", "both"], default="both")
    p.add_argument("--random", type=int, default=40)
    p.add_argument("--seed", type=int, default=382)
    p.add_argument("--skip-audit", action="store_true")
    args = p.parse_args()
    py = sys.executable
    BUILD.mkdir(exist_ok=True)
    if not args.skip_audit:
        run([py, "-m", "scripts.checks.verify_model"], cwd=ROOT)
        run([py, "-m", "scripts.cli.simulate", "--m", "3", "--k", "2", "--n", "5", "--rows", "8", "--cols", "8",
             "--wave-rows", "8", "--detailed-trace", "--trace", "rtl/build/tail.jsonl"],
            cwd=ROOT, stdout=subprocess.DEVNULL)
    exe, env = find_verilator()
    env["CXX"] = find_cxx()
    designs = ["fixed", "config"] if args.design == "both" else [args.design]
    ok = True
    summary = {}
    for d in designs:
        out = BUILD / d
        run([py, RTL / "tb" / "gen_vectors.py", "--design", d, "--out", out,
             "--random", args.random, "--seed", args.seed])
        ok &= simulate(build_tb(d, d, exe, env), out)
        chk = subprocess.run([py, RTL / "tb" / "check.py", "--expect", out / "expect.json",
                              "--log", out / "sim.log", "--tail-trace", BUILD / "tail.jsonl",
                              "--out", out / "results.json"])
        ok &= chk.returncode == 0
        summary[d] = json.loads((out / "results.json").read_text())["pass"] if \
            (out / "results.json").exists() else False
    print("REGRESSION", "PASS" if ok else "FAIL", summary)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
