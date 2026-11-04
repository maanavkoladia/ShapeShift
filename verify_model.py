"""Small deterministic implementation audit; no benchmarking/workload sweeps."""
from systolic import Config, Gemm, Simulator


def check(cfg, shape):
    a = [[(i * 3 + k * 5) % 11 - 5 for k in range(shape.k)] for i in range(shape.m)]
    b = [[(k * 7 + j * 2) % 13 - 6 for j in range(shape.n)] for k in range(shape.k)]
    trace = []
    result = Simulator(cfg).run(shape, a, b, trace.append, True)
    expected = [[sum(a[i][k] * b[k][j] for k in range(shape.k))
                 for j in range(shape.n)] for i in range(shape.m)]
    assert result["output"] == expected, "Numerical matrix mismatch"
    analytic_cycles = 0
    for n0 in range(0, shape.n, cfg.cols):
        for m0 in range(0, shape.m, cfg.wave_rows):
            for _ in range(0, shape.k, cfg.rows):
                analytic_cycles += min(cfg.wave_rows, shape.m-m0) + 2*cfg.rows + min(cfg.cols, shape.n-n0) - 2
    summary = result["summary"]
    assert summary["cycles"] == analytic_cycles == len(trace)
    assert sum(t["useful_macs"] for t in trace) == shape.m*shape.k*shape.n
    observed = [[0]*cfg.cols for _ in range(cfg.rows)]
    for index, record in enumerate(trace):
        assert record["cycle"] == index
        assert len(record["active_pes"]) == record["useful_macs"]
        assert len(set(record["active_pes"])) == record["useful_macs"]
        # Independently derive the legal MAC time at every physical PE.
        legal = set()
        if record["phase"] == "execute":
            mt = min(cfg.wave_rows, shape.m-record["m_start"])
            kt = min(cfg.rows, shape.k-record["k_start"])
            nt = min(cfg.cols, shape.n-record["n_start"])
            legal = {(r,c) for r in range(kt) for c in range(nt)
                     if 0 <= record["local_cycle"]-r-c < mt}
        assert set(record["active_pes"]) == legal
        for r,c in legal:
            observed[r][c] += 1
    assert observed == result["pe_mac_counts"]
    assert Simulator(cfg).run(shape)["summary"] == summary
    assert 0 < summary["mac_utilization"] <= 1
    print(f"PASS array={cfg.rows}x{cfg.cols}, wave_rows={cfg.wave_rows}, "
          f"MKN=({shape.m},{shape.k},{shape.n}), cycles={analytic_cycles}, "
          f"MACs={summary['useful_macs']}")


if __name__ == "__main__":
    # Degenerate, rectangular, all-axis tiling, short K drain, and default array.
    for config, shape in [
        (Config(1,1,1), Gemm(1,1,1)),
        (Config(2,2,2), Gemm(2,3,2)),
        (Config(2,3,2), Gemm(3,5,7)),
        (Config(4,3,3), Gemm(2,1,2)),
        (Config(1,4,2), Gemm(3,3,5)),
        (Config(4,1,2), Gemm(3,5,2)),
        (Config(), Gemm(2,3,2)),
    ]:
        check(config, shape)
    print("PASS exact integer outputs, independent timing, per-cycle MAC locations,")
    print("     per-PE counts, token invariants, shape/numeric timing equivalence.")
    print("Scope: focused model audit only; no workload benchmarks or RTL comparison.")
