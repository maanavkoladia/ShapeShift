"""Compare a tb_ss.sv log against model expectations from gen_vectors.py.

Checks, per job: enabled-clock count, LOAD/EXEC phase per step, the physical
MAC bitmap of every enabled step, output count per step, every output
coordinate exactly once with the exact value, lane, core and final flag, and
elapsed cycles = enabled clocks + logged stall cycles. Per GEMM: accumulated
K-tile partials equal exact integer matmul and each C element is final once.
Exits non-zero on any mismatch.
"""
import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path


def parse(path):
    st = dict(cases={}, cur=None, job=None, open_job=None, end=None, errors=[])
    for raw in path.read_text().splitlines():
        try:
            parse_line(raw.split(), raw, st)
        except (IndexError, ValueError, TypeError, KeyError):
            st["errors"].append(f"malformed or truncated log line: {raw!r}")
    return st["cases"], st["end"], st["errors"]


def parse_line(t, raw, st):
    if not t or t[0] == "H":
        return
    k, v = t[0], t[1:]
    if k == "END":
        st["end"] = dict(cycle=int(v[0]), tb_errors=int(v[1]))
        return
    if k == "E":
        st["errors"].append(raw)
        return
    n = [int(x) if x.lstrip("-").isdigit() else x for x in v]
    if k == "C":
        st["cur"] = st["cases"][n[1]] = dict(start=n[0], jobs=[], events=[], stall=set(),
                                             istall=set(), ostall=set(), marks=[], writes=[],
                                             pace=set())
        st["job"] = None
        return
    cur, job = st["cur"], st["job"]
    cur["events"].append((k, n))
    if k == "JA":
        st["job"] = st["open_job"] = dict(ja=n[0], mode=n[1], steps=[], outs=[], jd=None)
        cur["jobs"].append(st["job"])
    elif k == "S":
        job["steps"].append(dict(cyc=n[0], idx=n[1], phase=n[2], mac=int(v[3], 16)))
    elif k == "O":
        job["outs"].append(dict(cyc=n[0], idx=n[1], lane=n[2], core=n[3], m=n[4],
                                n=n[5], val=n[6], final=n[7]))
    elif k in ("B", "I"):
        cur["stall"].add(n[0])
        cur["istall" if k == "I" else "ostall"].add(n[0])
    elif k == "W":
        cur["writes"].append((n[0], n[1], n[2]))
    elif k == "P":
        cur["pace"].add(n[0])
    elif k == "JD":
        # job_done is registered, so it can follow the next case marker.
        st["open_job"]["jd"] = dict(cyc=n[0], perf_cycles=n[1], perf_steps=n[2])
    elif k == "K":
        cur["marks"].append(n[0])


def check_job(name, ji, exp, got, stall, fails):
    def fail(msg):
        fails.append(f"{name} job{ji}: {msg}")
    steps = got["steps"]
    if [s["idx"] for s in steps] != list(range(len(steps))):
        fail("non-contiguous step indices")
    if len(steps) != exp["steps"]:
        fail(f"enabled clocks {len(steps)} != model {exp['steps']}")
    for s in steps:
        want_phase = 1 if s["idx"] < exp["R"] else 2
        if s["phase"] != want_phase:
            fail(f"step {s['idx']} phase {s['phase']} != {want_phase}")
            break
    for j, (s, m) in enumerate(zip(steps, exp["mac"])):
        if s["mac"] != int(m, 16):
            fail(f"step {j} MAC bitmap {s['mac']:016x} != model {m}")
            break
    po = Counter(o["idx"] for o in got["outs"])
    for j, want in enumerate(exp["po"]):
        if po.get(j, 0) != want:
            fail(f"step {j}: {po.get(j, 0)} outputs != model {want}")
            break
    want = {(m, n): (val, lane, q) for m, n, val, lane, q in exp["outputs"]}
    seen = Counter((o["m"], o["n"]) for o in got["outs"])
    dup = [key for key, c in seen.items() if c > 1]
    if dup:
        fail(f"duplicate output coordinates {dup[:4]}")
    missing = set(want) - set(seen)
    extra = set(seen) - set(want)
    if missing or extra:
        fail(f"missing {sorted(missing)[:4]} extra {sorted(extra)[:4]}")
    for o in got["outs"]:
        w = want.get((o["m"], o["n"]))
        if w and (o["val"], o["lane"], o["core"]) != w:
            fail(f"output ({o['m']},{o['n']}) value/lane/core {(o['val'], o['lane'], o['core'])} != {w}")
            break
        if o["final"] != exp["k_last"]:
            fail(f"final flag {o['final']} != k_last {exp['k_last']}")
            break
    jd = got["jd"]
    if jd is None:
        fail("no job_done")
        return {}
    if jd["perf_steps"] != len(steps):
        fail(f"perf_steps {jd['perf_steps']} != logged steps {len(steps)}")
    if steps and jd["cyc"] != steps[-1]["cyc"] + 1:
        fail("job_done not one cycle after the final enabled clock")
    busy = range(got["ja"] + 1, jd["cyc"])
    stalls = sum(1 for c in busy if c in stall)
    if jd["perf_cycles"] != len(busy) or jd["perf_cycles"] != len(steps) + stalls:
        fail(f"elapsed {jd['perf_cycles']} != enabled {len(steps)} + stalls {stalls}")
    if got["outs"] and max(o["cyc"] for o in got["outs"]) > steps[-1]["cyc"]:
        fail("output after the final enabled clock")
    return dict(mode=exp["mode"], shape=exp["shape"], enabled=len(steps),
                model=exp["steps"], elapsed=jd["perf_cycles"], stalls=stalls,
                macs=sum(bin(s["mac"]).count("1") for s in steps),
                outputs=len(got["outs"]), k_last=exp["k_last"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--expect", type=Path, required=True)
    p.add_argument("--log", type=Path, required=True)
    p.add_argument("--tail-trace", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    exp = json.loads(args.expect.read_text())
    cases, end, errs = parse(args.log)
    fails = list(errs)
    if end is None:
        fails.append("simulation log has no END record")
    elif end["tb_errors"]:
        fails.append(f"testbench reported {end['tb_errors']} errors")
    report = dict(design=exp["design"], cases=[])
    taken_early = 0
    for ce in exp["cases"]:
        name = ce["name"]
        got = cases.get(ce["id"])
        if got is None:
            fails.append(f"{name}: case not executed")
            continue
        if len(got["jobs"]) != len(ce["jobs"]):
            fails.append(f"{name}: {len(got['jobs'])} jobs != {len(ce['jobs'])}")
            continue
        jobs = []
        for ji, (ej, gj) in enumerate(zip(ce["jobs"], got["jobs"])):
            if gj["mode"] != {"combined": 0, "row": 1, "col": 2, "four": 3}[ej["mode"]]:
                fails.append(f"{name} job{ji}: started under mode {gj['mode']}")
            jobs.append(check_job(name, ji, ej, gj, got["stall"], fails))
        istall = got["istall"]
        taken_early += sum(1 for gj in got["jobs"] for o in gj["outs"] if o["cyc"] in istall)
        # Assemble each GEMM: partial sums over K tiles, finals exactly once.
        for gid, grp in enumerate(ce["groups"]):
            acc, fin = defaultdict(int), Counter()
            for ej, gj in zip(ce["jobs"], got["jobs"]):
                if ej["group"] != gid:
                    continue
                for o in gj["outs"]:
                    acc[(o["m"], o["n"])] += o["val"]
                    fin[(o["m"], o["n"])] += o["final"]
            cmat = grp["c"]
            want = {(grp["moff"] + i, grp["noff"] + j): cmat[i][j]
                    for i in range(len(cmat)) for j in range(len(cmat[0]))}
            if dict(acc) != want:
                fails.append(f"{name} gemm{gid}: assembled C != exact matmul")
            if any(fin[key] != 1 for key in want) or set(fin) - set(want):
                fails.append(f"{name} gemm{gid}: final flag not exactly once per C element")
        steps_all = [s for gj in got["jobs"] for s in gj["steps"]]
        outs_all = [o for gj in got["jobs"] for o in gj["outs"]]
        summary = dict(name=name, jobs=jobs, enabled=len(steps_all),
                       elapsed=sum(j.get("elapsed", 0) for j in jobs),
                       macs=sum(bin(s["mac"]).count("1") for s in steps_all),
                       partials=len(outs_all), finals=sum(o["final"] for o in outs_all))
        fx = ce["info"].get("fixture")
        if fx:
            for key in ("enabled", "macs", "finals", "partials"):
                if key in fx and summary[key] != fx[key]:
                    fails.append(f"{name}: {key} {summary[key]} != handoff fixture {fx[key]}")
            summary["fixture"] = fx
        fm = ce["info"].get("full_model")
        if fm:
            if [format(s["mac"], "016x") for s in steps_all] != fm["mac"]:
                fails.append(f"{name}: concatenated K-tile MAC trace != single model run")
            for key, val in (("enabled", fm["cycles"]), ("partials", fm["partial_outputs"]),
                             ("finals", fm["final_outputs"]), ("macs", fm["useful_macs"])):
                if summary[key] != val:
                    fails.append(f"{name}: {key} {summary[key]} != model {val}")
        if ce["info"].get("tail_trace") and args.tail_trace:
            ref = [json.loads(x) for x in args.tail_trace.read_text().splitlines() if x]
            refmac = [sum(1 << (r * 8 + c) for r, c in t["active_pes"]) for t in ref]
            if [s["mac"] for s in steps_all] != refmac:
                fails.append(f"{name}: RTL MAC trace != simulate.py --detailed-trace")
            summary["simulate_py_trace_match"] = True
        if ce["info"].get("expect_stalls") and not any(j.get("stalls") for j in jobs):
            fails.append(f"{name}: expected stalls were not exercised")
        if ce["info"].get("writes"):
            src = sum(s for _, s, _ in got["writes"])
            dl = sum(d for _, _, d in got["writes"])
            want = ce["info"]["writes"]
            if (src, dl) != (want["source"], want["delivered"]):
                fails.append(f"{name}: writes source/delivered {(src, dl)} != {want}")
            summary["writes"] = dict(source=src, delivered=dl)
        if got["marks"] and got["jobs"] and got["jobs"][-1]["jd"]:
            summary["breakdown"] = breakdown(got)
        if ce["info"].get("study"):
            summary["study"] = ce["info"]["study"]
        if ce["info"].get("shared_port"):
            first_job = got["jobs"][0]
            summary["shared_port"] = dict(
                writes=first_job["ja"] - got["marks"][0],
                elapsed=got["jobs"][-1]["jd"]["cyc"] - 1 - got["marks"][0] + 1)
        if ce["info"].get("mode_switch"):
            summary["mode_switch"] = mode_metrics(got, fails, name)
        report["cases"].append(summary)
    report["outputs_taken_during_input_stall"] = taken_early
    report["failures"] = fails
    report["pass"] = not fails
    args.out.write_text(json.dumps(report, indent=1) + "\n")
    print(f"[{exp['design']}] {len(report['cases'])} cases, "
          f"{sum(len(c['jobs']) for c in report['cases'])} jobs, "
          f"{sum(c['macs'] for c in report['cases'])} MACs checked, "
          f"{taken_early} outputs taken during input stall")
    for f in fails[:40]:
        print("FAIL", f)
    print("PASS" if not fails else f"FAILED ({len(fails)} mismatches)")
    sys.exit(0 if not fails else 1)


def breakdown(got):
    """Classify every cycle from the first mark to the final enabled clock.

    Priority: compute (enabled clock) > output stall > input stall > load
    (operand write cycle, or an idle cycle of a sub-word-rate link) > accept (command
    handshake) > switch (waiting for a requested mode with nothing else
    happening) > gap (testbench sequencing). Categories sum to the total.
    """
    start = got["marks"][0]
    end = got["jobs"][-1]["jd"]["cyc"] - 1
    steps = {s["cyc"] for j in got["jobs"] for s in j["steps"]}
    wcyc = sorted(c for c, _, _ in got["writes"] if c >= start)
    ja = {j["ja"] for j in got["jobs"]}
    windows, mr = [], None
    for k, n in got["events"]:
        if k == "MR":
            mr = n[0]
        elif k == "MY" and mr is not None:
            windows.append((mr, n[0]))
            mr = None
    cats = dict(compute=0, out_stall=0, in_stall=0, load=0, accept=0, switch=0, gap=0)
    wset = set(wcyc) | got["pace"]
    for c in range(start, end + 1):
        if c in steps:
            cats["compute"] += 1
        elif c in got["ostall"]:
            cats["out_stall"] += 1
        elif c in got["istall"]:
            cats["in_stall"] += 1
        elif c in wset:
            cats["load"] += 1
        elif c in ja:
            cats["accept"] += 1
        elif any(lo <= c < hi for lo, hi in windows):
            cats["switch"] += 1
        else:
            cats["gap"] += 1
    cats["total"] = end - start + 1
    cats["write_cycles"] = len(wcyc)
    cats["source_words"] = sum(s for c, s, _ in got["writes"] if c >= start)
    cats["delivered_words"] = sum(d for c, _, d in got["writes"] if c >= start)
    cats["switch_latency"] = [hi - lo for lo, hi in windows if lo >= start]
    cats["mode_changes"] = len([w for w in windows if w[0] >= start])
    return cats


def mode_metrics(got, fails, name):
    """Request, accept, ready, and drain cycles for each mode request."""
    ev = got["events"]
    out = []
    for i, (k, n) in enumerate(ev):
        if k != "MR":
            continue
        mr = n[0]
        ma = next((m[0] for kk, m in ev[i:] if kk == "MA"), None)
        my = next((m[0] for kk, m in ev[i:] if kk == "MY"), None)
        old = [j for j in got["jobs"] if j["ja"] < mr and j["jd"] and j["jd"]["cyc"] > mr]
        nxt = next((j for j in got["jobs"] if j["ja"] > mr), None)
        rec = dict(mode=n[1], request=mr, accept=ma, ready=my,
                   request_to_accept=ma - mr, request_to_ready=my - mr)
        if old:
            last_out = max(o["cyc"] for o in old[0]["outs"])
            rec.update(inflight=True, old_last_output=last_out,
                       drain=last_out - mr + 1, after_drain_to_ready=my - last_out)
            if ma <= last_out:
                fails.append(f"{name}: mode accepted before old results transferred")
        else:
            rec["inflight"] = False
        if nxt:
            rec["next_job_accept"] = nxt["ja"]
            if nxt["ja"] < my:
                fails.append(f"{name}: job accepted before the new mode was ready")
        out.append(rec)
    return out


if __name__ == "__main__":
    main()
