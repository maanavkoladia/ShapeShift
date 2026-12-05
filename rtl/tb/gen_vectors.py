"""Generate RTL stimulus and model-derived expectations for tb_ss.sv.

Every expected number comes from systolic.Simulator, run once per logical
core with that core's physical rows, columns, and matrix slices. Stimulus is a
whitespace-separated integer stream; opcodes are documented in OPCODES below
and in rtl/README.md.
"""
import argparse
import json
import random
import sys
from itertools import permutations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from systolic import Config, Gemm, Simulator  # noqa: E402

OPCODES = dict(end=0, case=1, write=2, job=3, mode=4, wait_idle=5, ready=6,
               ready_stall=7, in_stall=8, in_stall_at=9, mark=11, idle=12,
               wait_mode=13, pace=15)
MODES = dict(combined=0, row=1, col=2, four=3)
# Per mode: physical rows R, columns C, M capacity per core, and per core q:
# (first physical row, first physical column, A edge, B edge).
GEOM = {
    "combined": dict(R=8, C=8, maxm=16, cores={0: (0, 0, 0, 0)}),
    "row": dict(R=4, C=8, maxm=16, cores={0: (0, 0, 0, 0), 1: (4, 0, 0, 1)}),
    "col": dict(R=8, C=4, maxm=8, cores={0: (0, 0, 0, 0), 1: (0, 4, 1, 0)}),
    "four": dict(R=4, C=4, maxm=8, cores={2 * br + bc: (4 * br, 4 * bc, bc, br)
                                          for br in range(2) for bc in range(2)}),
}
HANDOFF_GOLDEN_CLOCKS = dict(combined=30, row=18, col=26, four=14)


def matmul(a, b):
    return [[sum(a[i][k] * b[k][j] for k in range(len(b))) for j in range(len(b[0]))]
            for i in range(len(a))]


def det_mats(m, k, n, salt=0):
    a = [[(i * 3 + kk * 5 + salt) % 11 - 5 for kk in range(k)] for i in range(m)]
    b = [[(kk * 7 + j * 2 + salt) % 13 - 6 for j in range(n)] for kk in range(k)]
    return a, b


def edge_mats(m, k, n):
    av, bv = [-128, 127, -1, 0, 1, -127], [127, -128, 1, -1, 0, -128]
    a = [[av[(i + kk) % 6] for kk in range(k)] for i in range(m)]
    b = [[bv[(kk * 2 + j) % 6] for j in range(n)] for kk in range(k)]
    return a, b


def rand_mats(rng, m, k, n):
    return ([[rng.randint(-128, 127) for _ in range(k)] for _ in range(m)],
            [[rng.randint(-128, 127) for _ in range(n)] for _ in range(k)])


def plan(mode, a, b, moff=0, noff=0):
    """Split one GEMM into K-tile jobs whose cores own disjoint M/N ranges."""
    g = GEOM[mode]
    M, K, N = len(a), len(b), len(b[0])
    rs, cs = mode in ("row", "four"), mode in ("col", "four")
    m_parts = [(0, M)]
    if rs and M > 1:
        h = (M + 1) // 2
        m_parts = [(0, h), (h, M)]
    n_parts = [(0, N)] if not cs or N <= g["C"] else [(0, g["C"]), (g["C"], N)]
    for lo, hi in m_parts:
        assert hi - lo <= g["maxm"], "M exceeds per-core wave capacity"
    for lo, hi in n_parts:
        assert hi - lo <= g["C"], "N exceeds per-core columns"
    jobs = []
    for k0 in range(0, K, g["R"]):
        kt = min(g["R"], K - k0)
        cores = []
        for bi, (ms, me) in enumerate(m_parts):
            for bj, (ns, ne) in enumerate(n_parts):
                q = {"combined": 0, "row": bi, "col": bj, "four": 2 * bi + bj}[mode]
                cores.append(dict(q=q, m=me - ms, k=kt, n=ne - ns, moff=moff + ms,
                                  noff=noff + ns,
                                  a=[row[k0:k0 + kt] for row in a[ms:me]],
                                  b=[row[ns:ne] for row in b[k0:k0 + kt]]))
        jobs.append(dict(mode=mode, k_last=int(k0 + kt == K), cores=cores))
    return jobs


def model_job(job):
    """Run the fixed Python model for each logical core and map to physical PEs."""
    g = GEOM[job["mode"]]
    per_core, steps = [], 0
    for cj in job["cores"]:
        trace = []
        res = Simulator(Config(g["R"], g["C"], g["maxm"])).run(
            Gemm(cj["m"], cj["k"], cj["n"]), cj["a"], cj["b"], trace.append, True)
        per_core.append((cj, trace, res))
        steps = max(steps, len(trace))
    mac = [0] * steps
    po = [0] * steps
    outputs = []
    macs = 0
    core_cycles = []
    for cj, trace, res in per_core:
        r0, c0, _, _ = g["cores"][cj["q"]]
        core_cycles.append(res["summary"]["cycles"])
        macs += res["summary"]["useful_macs"]
        for j, rec in enumerate(trace):
            for r, c in rec["active_pes"]:
                mac[j] |= 1 << ((r0 + r) * 8 + c0 + c)
            po[j] += rec["partial_outputs"]
        ob = (r0 + g["R"] - 1) // 4
        for i in range(cj["m"]):
            for j in range(cj["n"]):
                outputs.append([cj["moff"] + i, cj["noff"] + j, res["output"][i][j],
                                ob * 8 + c0 + j, cj["q"]])
    return dict(mode=job["mode"], k_last=job["k_last"], steps=steps, R=g["R"],
                mac=[format(x, "016x") for x in mac], po=po, outputs=outputs,
                macs=macs, core_cycles=core_cycles,
                shape=[[cj["q"], cj["m"], cj["k"], cj["n"]] for cj in job["cores"]])


class Case:
    def __init__(self, name, cid, hw):
        self.name, self.id, self.hw = name, cid, hw
        self.ops = [[OPCODES["case"], cid]]
        self.jobs, self.groups, self.info = [], [], {}

    def op(self, name, *args):
        self.ops.append([OPCODES[name], *args])
        if name == "mode":
            self.hw["mode"] = args[0]

    def write_job(self, job, mcast=False, link=None):
        """Emit the job's operand writes; returns (source transfers, deliveries).

        link=None: one A and one B write per cycle (separate 1-word ports).
        link=P: a shared operand link carrying P words per cycle (A and B
        mixed); P < 1 inserts idle cycles. Requires the TB NWR >= max(1, P).
        """
        aw, bw = job_writes(job, mcast)
        if link is None:
            for i in range(max(len(aw), len(bw))):
                grp = ([aw[i]] if i < len(aw) else []) + ([bw[i]] if i < len(bw) else [])
                self.op("write", len(grp), *[x for w in grp for x in w])
        else:
            merged = [w for pair in zip(aw, bw) for w in pair]
            merged += aw[len(bw):] + bw[len(aw):]
            per, gap = (int(link), 0) if link >= 1 else (1, round(1 / link) - 1)
            for i in range(0, len(merged), per):
                grp = merged[i:i + per]
                self.op("write", len(grp), *[x for w in grp for x in w])
                if gap and i + per < len(merged):
                    self.op("pace", gap)
        src = len(aw) + len(bw)
        return src, src + sum(w[5] for w in aw + bw)

    def ensure_mode(self, mode, wait=True):
        if MODES[mode] != self.hw["mode"]:
            self.op("mode", MODES[mode])
            if wait:
                self.op("wait_mode")

    def issue_job(self, job, group=None):
        self.ensure_mode(job["mode"])
        fields = [MODES[job["mode"]], job["k_last"]]
        by_q = {cj["q"]: cj for cj in job["cores"]}
        for q in range(4):
            cj = by_q.get(q)
            fields += ([1, cj["m"], cj["k"], cj["n"], cj["moff"], cj["noff"]]
                       if cj else [0, 0, 0, 0, 0, 0])
        self.op("job", *fields)
        exp = model_job(job)
        exp["group"] = group
        self.jobs.append(exp)
        return exp

    def run_gemm(self, mode, a, b, moff=0, noff=0, wait=True, mcast=False, link=None,
                 mapping=None, overlap_mode=False):
        """Write, issue and (optionally) drain every K-tile job of one GEMM.

        mapping=None uses the two-way demonstration split (plan); otherwise
        plan_tiled with that mapping. overlap_mode issues any mode request
        before the operand writes, so the switch overlaps loading.
        """
        gid = len(self.groups)
        self.groups.append(dict(a=a, b=b, moff=moff, noff=noff, mode=mode,
                                c=matmul(a, b)))
        jobs = (plan(mode, a, b, moff, noff) if mapping is None
                else plan_tiled(mode, a, b, mapping, moff, noff))
        if overlap_mode:
            self.ensure_mode(mode, wait=False)
        for job in jobs:
            self.write_job(job, mcast, link)
            self.issue_job(job, gid)
            if wait:
                self.op("wait_idle")
        return gid

    def to_json(self):
        return dict(name=self.name, id=self.id, jobs=self.jobs, groups=self.groups,
                    info=self.info)


def job_writes(job, mcast=False):
    """Per-word writes (port, edge, row|col, m|k, byte, mcast) for one job.

    With mcast, a word needed at the same row/column and address by an edge-0
    core and an edge-1 core is sent once and delivered to both banks.
    """
    g = GEOM[job["mode"]]
    aw, bw = {}, {}
    for cj in job["cores"]:
        r0, c0, ae, be = g["cores"][cj["q"]]
        for kk in range(cj["k"]):
            for i in range(cj["m"]):
                aw.setdefault((r0 + kk, i), {})[ae] = cj["a"][i][kk] & 0xFF
            for j in range(cj["n"]):
                bw.setdefault((c0 + j, kk), {})[be] = cj["b"][kk][j] & 0xFF
    out = []
    for port, words, lim in ((0, aw, 8), (1, bw, 4)):
        lst = []
        for (rc, addr), by_edge in sorted(words.items()):
            if mcast and len(by_edge) == 2 and by_edge[0] == by_edge[1] and addr < lim:
                lst.append((port, 0, rc, addr, by_edge[0], 1))
            else:
                lst += [(port, e, rc, addr, d, 0) for e, d in sorted(by_edge.items())]
        out.append(lst)
    return out[0], out[1]


def chunks(total, parts):
    base, extra = divmod(total, parts)
    out, start = [], 0
    for p in range(parts):
        size = base + (p < extra)
        out.append((start, size))
        start += size
    return out


def plan_tiled(mode, a, b, mapping="balanced", moff=0, noff=0):
    """Rounds of concurrent output tiles, each visiting its K tiles as jobs.

    mapping="python" mirrors systolic.fabric.Fabric.run: tiles of wave_rows x C
    in N-major order, `cores` tiles per round. mapping="balanced" splits M and
    N evenly so every core in a round gets work, and keeps cores that share an
    A row range in one block row and cores that share a B column range in one
    block column. Within each round, cores are placed to maximize multicast
    sharing; this does not change unicast traffic or timing.
    """
    g = GEOM[mode]
    M, K, N = len(a), len(b), len(b[0])
    ncores, R, C, maxm = len(g["cores"]), g["R"], g["C"], g["maxm"]
    rs, cs = mode in ("row", "four"), mode in ("col", "four")
    if mapping == "python":
        m_rng = [(m0, min(maxm, M - m0)) for m0 in range(0, M, maxm)]
        n_rng = [(n0, min(C, N - n0)) for n0 in range(0, N, C)]
        tiles = [(mr, nr) for nr in n_rng for mr in m_rng]
        rounds = [tiles[i:i + ncores] for i in range(0, len(tiles), ncores)]
    else:
        mc = -(-M // maxm)
        if rs and mc % 2 and mc < M:
            mc += 1
        nc = -(-N // C)
        if cs and nc % 2 and nc < N:
            nc += 1
        m_rng, n_rng = chunks(M, mc), chunks(N, nc)
        mstep, nstep = (2 if rs else 1), (2 if cs else 1)
        rounds = []
        for i in range(0, len(m_rng), mstep):
            for j in range(0, len(n_rng), nstep):
                rounds.append([(mr, nr) for mr in m_rng[i:i + mstep] for nr in n_rng[j:j + nstep]])
    jobs = []
    for rnd in rounds:
        best = None
        for perm in permutations(sorted(g["cores"]), len(rnd)):
            cand = []
            for k0 in range(0, K, R):
                kt = min(R, K - k0)
                cores = [dict(q=q, m=ms, k=kt, n=ns, moff=moff + m0, noff=noff + n0,
                              a=[row[k0:k0 + kt] for row in a[m0:m0 + ms]],
                              b=[row[n0:n0 + ns] for row in b[k0:k0 + kt]])
                         for q, ((m0, ms), (n0, ns)) in zip(perm, rnd)]
                cand.append(dict(mode=mode, k_last=int(k0 + kt == K), cores=cores))
            words = sum(len(x) + len(y) for x, y in (job_writes(j, True) for j in cand))
            if best is None or words < best[0]:
                best = (words, cand)
        jobs += best[1]
    return jobs


def full_model(a, b, R, C, w):
    trace = []
    res = Simulator(Config(R, C, w)).run(Gemm(len(a), len(b), len(b[0])), a, b,
                                         trace.append, True)
    s = res["summary"]
    return dict(cycles=s["cycles"], partial_outputs=s["partial_outputs"],
                final_outputs=s["final_outputs"], useful_macs=s["useful_macs"],
                mac=[format(sum(1 << (r * 8 + c) for r, c in t["active_pes"]), "016x")
                     for t in trace])


def build(design, n_random, seed):
    modes = list(MODES) if design == "config" else ["combined"]
    cases = []
    hw = dict(mode=MODES["combined"])

    def new(name):
        c = Case(name, len(cases), hw)
        cases.append(c)
        return c

    # 1. Golden (8,4,8) in every mode, plus zero and INT8-edge operands.
    for mode in modes:
        for kind, mats in (("golden", det_mats(8, 4, 8)), ("zeros", ([[0] * 4] * 8, [[0] * 8] * 4)),
                           ("int8edge", edge_mats(8, 4, 8))):
            c = new(f"{kind}_{mode}")
            c.run_gemm(mode, *mats)
            if kind == "golden":
                c.info["fixture"] = dict(enabled=HANDOFF_GOLDEN_CLOCKS[mode], macs=256,
                                         finals=64, partials=64)
                assert c.jobs[0]["steps"] == HANDOFF_GOLDEN_CLOCKS[mode]
    # 2. Tails: (3,2,5) combined, plus uneven tiles in every split mode.
    c = new("tail_combined_3x2x5")
    c.run_gemm("combined", *det_mats(3, 2, 5, 1))
    c.info["fixture"] = dict(enabled=22, macs=30, finals=15, partials=15)
    c.info["tail_trace"] = True
    tails = dict(row=(5, 3, 7), col=(5, 6, 7), four=(7, 3, 6))
    for mode in modes:
        if mode in tails:
            c = new(f"tail_{mode}_{'x'.join(map(str, tails[mode]))}")
            c.run_gemm(mode, *det_mats(*tails[mode], 2))
    # 3. Smallest tile, then a second job with different weights (stale state).
    for mode in modes:
        c = new(f"smallest_then_new_weights_{mode}")
        c.run_gemm(mode, [[3]], [[-7]])
        c.run_gemm(mode, [[-5]], [[11]])
        g = GEOM[mode]
        c.run_gemm(mode, *det_mats(min(8, g["maxm"]), g["R"], g["C"], 3))
        c.run_gemm(mode, *det_mats(2, 1, 3, 4))
    # Multi-K: testbench drives the K-tile sequence; final flag on the last tile.
    c = new("multik_combined_3x9x5")
    a, b = det_mats(3, 9, 5, 5)
    c.run_gemm("combined", a, b)
    c.info["full_model"] = full_model(a, b, 8, 8, 16)
    c.info["fixture"] = dict(enabled=44, partials=30, finals=15, macs=135)
    if design == "config":
        for mode, shp in (("row", (6, 7, 8)), ("col", (8, 13, 7)), ("four", (5, 6, 7))):
            c = new(f"multik_{mode}_{'x'.join(map(str, shp))}")
            c.run_gemm(mode, *det_mats(*shp, 6))
    # 4. Output backpressure mid-wave and at the final beat; input stalls.
    for mode in modes:
        c = new(f"backpressure_{mode}")
        a, b = det_mats(8, 4, 8, 7)
        job = plan(mode, a, b)[0]
        c.groups.append(dict(a=a, b=b, moff=0, noff=0, mode=mode, c=matmul(a, b)))
        c.write_job(job)
        exp = model_job(job)
        beats = sum(1 for p in exp["po"] if p)
        R = GEOM[mode]["R"]
        c.op("ready_stall", 2, 3)
        c.op("ready_stall", beats - 1, 5)
        c.op("in_stall_at", 1, 2)
        c.op("in_stall_at", R + 5, 3)
        c.issue_job(job, 0)
        c.op("wait_idle")
        c.info["expect_stalls"] = True
    # Output ready held low while the input is stalled (pending result taken early).
    for mode in modes:
        c = new(f"overlap_stall_{mode}")
        c.op("ready", 1, 96, 0x3A5F)
        c.op("in_stall", 1, 90, 0x5C21)
        c.run_gemm(mode, *det_mats(8, 4, 8, 8))
    # 5. Mode change while the previous job still has in-flight results.
    if design == "config":
        c = new("mode_switch")
        a, b = det_mats(8, 4, 8, 9)
        gid = c.run_gemm("combined", a, b, wait=False)
        # Request ROW one cycle after the combined job starts; hold it while busy.
        c.op("mode", MODES["row"])
        # The next job (row split, top core reuses the same stored A and B) is
        # presented while the request is pending and must wait for the switch.
        c.groups.append(dict(a=a, b=b, moff=0, noff=0, mode="row", c=matmul(a, b)))
        c.issue_job(dict(mode="row", k_last=1, cores=[dict(
            q=0, m=8, k=4, n=8, moff=0, noff=0, a=a, b=b)]), gid + 1)
        c.op("mode", MODES["four"])
        b4 = [r[:4] for r in b]
        c.groups.append(dict(a=a, b=b4, moff=0, noff=0, mode="four", c=matmul(a, b4)))
        c.issue_job(dict(mode="four", k_last=1, cores=[dict(
            q=0, m=8, k=4, n=4, moff=0, noff=0, a=a, b=b4)]), gid + 2)
        c.op("wait_idle")
        c.op("mode", MODES["col"])
        c.op("wait_mode")
        c.run_gemm("col", *det_mats(8, 4, 8, 10))
        c.op("mode", MODES["combined"])
        c.op("wait_mode")
        c.run_gemm("combined", *det_mats(8, 4, 8, 11))
        c.info["mode_switch"] = True
    # Shared-port timing: identical operand ports and result service rate.
    for mode in modes:
        c = new(f"shared_port_{mode}")
        c.ensure_mode(mode)
        c.op("mark", 1)
        c.op("ready", 2, 2, 0)
        c.run_gemm(mode, *det_mats(8, 4, 8, 12))
        c.info["shared_port"] = True
    # Multicast operand writes and multi-round tiled mappings.
    if design == "config":
        for mode in ("row", "col", "four"):
            c = new(f"multicast_{mode}")
            src, dl = 0, 0
            a, b = det_mats(8, 4, 8, 13)
            c.groups.append(dict(a=a, b=b, moff=0, noff=0, mode=mode, c=matmul(a, b)))
            c.ensure_mode(mode)
            for job in plan_tiled(mode, a, b):
                s, d = c.write_job(job, mcast=True)
                src, dl = src + s, dl + d
                c.issue_job(job, len(c.groups) - 1)
                c.op("wait_idle")
            assert src == 64 and dl > src
            c.info["writes"] = dict(source=src, delivered=dl)
    for mapping in ("balanced", "python"):
        for mode in modes:
            c = new(f"tiled_{mapping}_{mode}_20x11x13")
            c.run_gemm(mode, *det_mats(20, 11, 13, 14), mapping=mapping,
                       mcast=design == "config", overlap_mode=True)
    # 6. Deterministic randomized cases across legal modes, tails and stalls.
    rng = random.Random(seed)
    for i in range(n_random):
        mode = rng.choice(modes)
        g = GEOM[mode]
        c = new(f"random_{i}_{mode}")
        if rng.random() < 0.6:
            c.op("ready", 1, rng.choice([32, 64, 128]), rng.randint(1, 0xFFFF))
        if rng.random() < 0.5:
            c.op("in_stall", 1, rng.choice([16, 48, 80]), rng.randint(1, 0xFFFF))
        for _ in range(rng.randint(1, 3)):
            if rng.random() < 0.5:
                M = rng.randint(1, g["maxm"] * (2 if mode in ("row", "four") else 1))
                N = rng.randint(1, g["C"] * (2 if mode in ("col", "four") else 1))
                K = rng.randint(1, 2 * g["R"] + 3)
                c.run_gemm(mode, *rand_mats(rng, M, K, N),
                           moff=rng.randint(0, 200), noff=rng.randint(0, 200))
            else:
                M, K, N = rng.randint(1, 40), rng.randint(1, 20), rng.randint(1, 20)
                c.run_gemm(mode, *rand_mats(rng, M, K, N), moff=rng.randint(0, 200),
                           noff=rng.randint(0, 200),
                           mapping=rng.choice(["balanced", "python"]),
                           mcast=design == "config" and rng.random() < 0.7,
                           overlap_mode=rng.random() < 0.5)
    stim = []
    for c in cases:
        stim += [" ".join(map(str, o)) for o in c.ops]
    stim.append("0")
    return stim, dict(design=design, seed=seed, cases=[c.to_json() for c in cases])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--design", choices=["fixed", "config"], required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--random", type=int, default=40)
    p.add_argument("--seed", type=int, default=382)
    args = p.parse_args()
    stim, exp = build(args.design, args.random, args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "stim.txt").write_text("\n".join(stim) + "\n", encoding="utf-8")
    (args.out / "expect.json").write_text(json.dumps(exp) + "\n", encoding="utf-8")
    print(f"{args.design}: {len(exp['cases'])} cases, "
          f"{sum(len(c['jobs']) for c in exp['cases'])} jobs -> {args.out}")


if __name__ == "__main__":
    main()
