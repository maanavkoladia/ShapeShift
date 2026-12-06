"""Audit dataset coverage/invariants and two large uncached DNN examples."""
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from systolic import Gemm, Simulator
from analyze_results import read_rows
from measured_waves import CONFIG, pe_counts, wave_keys
from workloads import workloads


def direct_check(shape):
    result = Simulator(CONFIG).run(Gemm(*shape))
    return shape,result


def main():
    out = ROOT/"results/baseline64"
    rows = read_rows(out/"gemm_utilization_64x64.csv")
    lookup = {(r['M'],r['K'],r['N']):r for r in rows}
    expected = {(w.m,w.k,w.n) for w in workloads()}
    assert len(lookup)==len(rows)==50071
    assert set(lookup)==expected
    for r in rows:
        assert r['array_rows']==r['array_cols']==64 and r['wave_rows']==128
        assert r['cycles']==r['execution_cycles']+r['preload_cycles']
        assert r['preload_cycles']==64*r['waves']
        assert r['useful_macs']==r['M']*r['K']*r['N']
        assert r['available_pe_cycles']==4096*r['cycles']
        assert r['idle_pe_cycles']==r['available_pe_cycles']-r['useful_macs']
        assert r['final_outputs']==r['M']*r['N']
        assert 0 < r['mac_utilization'] <= r['execution_mac_utilization'] <= 1
        assert abs(r['mac_utilization']-r['useful_macs']/r['available_pe_cycles']) < 1e-15
        assert abs(r['mean_active_pes']+r['mean_idle_pes']-4096)<1e-9
    for k in [64,256,768]:
        assert sum('boundary' in r['categories'].split(';') and r['K']==k for r in rows)==128*128
    cache = {}
    with (out/'measured_waves.jsonl').open() as handle:
        for line in handle:
            record = json.loads(line)
            key = tuple(record['key'])
            assert key not in cache
            counts = pe_counts(record)
            assert len(counts)==4096
            assert sum(counts)==record['summary']['useful_macs']
            assert all(0<=c<=record['summary']['cycles'] for c in counts)
            cache[key] = record
    required = {key for w in workloads() for key in wave_keys(w.m,w.k,w.n)}
    assert required <= cache.keys()
    manifest = json.loads((out/'manifest.json').read_text())
    assert manifest['simulator_sha256']==hashlib.sha256((ROOT/'systolic/model.py').read_bytes()).hexdigest()
    assert manifest['csv_sha256']==hashlib.sha256((out/'gemm_utilization_64x64.csv').read_bytes()).hexdigest()
    reports = []
    # One long-M CNN, and one Transformer shape with many K/N tiles and an M tail.
    with ProcessPoolExecutor(max_workers=2) as pool:
        for shape,result in pool.map(direct_check,[(12544,147,64),(197,768,768)]):
            row = lookup[shape]
            for key,value in result['summary'].items():
                if key in row:
                    assert row[key]==value,(shape,key)
            reconstructed = [0]*4096
            for key in wave_keys(*shape):
                for index,count in enumerate(pe_counts(cache[key])):
                    reconstructed[index] += count
            assert reconstructed==[v for row_counts in result['pe_mac_counts'] for v in row_counts]
            reports.append({'MKN':shape,'cycles':row['cycles'],'all_counters_and_pes_match':True})
            print(f'PASS direct full DNN GEMM {shape}: {row["cycles"]} cycles',flush=True)
    report = dict(dataset_rows=len(rows),unique_rows=len(lookup),required_wave_shapes=len(required),
                  stored_wave_records=len(cache),coverage_and_invariants='pass',
                  raw_pe_count_integrity='pass',model_and_csv_hashes='pass',direct_dnn_checks=reports)
    (out/'dataset_validation.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':
    main()
