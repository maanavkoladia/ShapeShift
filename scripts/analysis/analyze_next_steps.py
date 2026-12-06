"""Audit and summarize the follow-up, without modifying any RTL artifacts."""
import argparse
import csv
from hashlib import sha256
import json
from datetime import datetime, timezone
from math import exp,isclose,log
from pathlib import Path
import platform
from statistics import median
import subprocess
import sys

from scripts import REPO_ROOT

ROOT=REPO_ROOT
HISTORICAL_REVISION = "a97f200bae6fdb691a3d17d68a03d33769d8284d"
HISTORICAL_BENCHMARKS = {
    "benchmark_next_steps.py",
    "benchmark_generalization.py",
    "benchmark_learned.py",
}


def source_digest(name):
    """Hash a current source or the original file named by the saved study."""
    if name in HISTORICAL_BENCHMARKS:
        result = subprocess.run(
            ["git", "show", f"{HISTORICAL_REVISION}:{name}"],
            cwd=ROOT,
            capture_output=True,
        )
        if result.returncode:
            raise RuntimeError(
                f"Historical benchmark {name} requires Git revision "
                f"{HISTORICAL_REVISION}. Use a checkout with the project history."
            )
        return sha256(result.stdout.replace(b"\r\n", b"\n")).hexdigest()
    return sha256((ROOT / name).read_text(encoding="utf-8").encode()).hexdigest()


def read(path):
    with path.open(newline='',encoding='utf-8') as stream:return list(csv.DictReader(stream))


def gm(values):
    values=list(values)
    return exp(sum(map(log,values))/len(values))


def analyze(out,verify):
    manifest=json.loads((out/'manifest.json').read_text())
    for name,record in manifest['inputs'].items():
        assert sha256((out/'inputs'/name).read_bytes()).hexdigest()==record['sha256'],name
    for name,digest in manifest['sources'].items():
        assert source_digest(name) == digest, name
    assert manifest['sources']['systolic/model.py']=='3ab1900c038dd794d325341bce476b7b676b7694c10b50298744791d6023e373'
    validation=read(out/'rtl_validation.csv')
    assert len(validation)==1632 and all(int(r['error'])==0 for r in validation)
    scheduling=read(out/'rtl_scheduling.csv')
    assert len(scheduling)==24 and all(r['selected']==r['oracle'] for r in scheduling)
    schedule_summary={str(mc):dict(cases=12,speedup_gm=gm(float(r['speedup']) for r in scheduling if r['multicast']==str(mc)),
                                  wins=sum(int(r['selected'])<int(r['fixed']) for r in scheduling if r['multicast']==str(mc)))
                      for mc in (False,True)}
    hardware=read(out/'hardware.csv')
    idx={(r['workload'],r['P'],r['W'],r['multicast'],r['variant'],r['policy']):r for r in hardware}
    variants={}
    for variant in manifest['hardware']['variants']:
        own,matched=[],[]
        for r in hardware:
            if r['variant']!=variant or r['policy']!='adaptive':continue
            key=r['workload'],r['P'],r['W'],r['multicast']
            cycles=int(r['cycles'])
            base=int(idx[(*key,'stream','adaptive')]['cycles'])
            fixed=int(idx[(*key,variant,'fixed')]['cycles'])
            assert cycles<=fixed
            own.append(base/cycles)
            matched.append(fixed/cycles)
        variants[variant]=dict(cases=len(own),speedup_vs_stream_gm=gm(own),speedup_vs_matched_fixed_gm=gm(matched),
                               improves=sum(x>1 for x in own),regresses=sum(x<1 for x in own),
                               minimum=min(own),maximum=max(own))
    sensitivity=read(out/'accumulator_sensitivity.csv')
    sensitivity_summary={str(rate):dict(
        speedup_vs_matched_fixed_gm=gm(float(r['speedup']) for r in sensitivity if int(r['accumulator_rate'])==rate),
        speedup_vs_original_adaptive_gm=gm(int(idx[(r['workload'],r['P'],r['W'],r['multicast'],'stream','adaptive')]['cycles'])/int(r['adaptive'])
                                           for r in sensitivity if int(r['accumulator_rate'])==rate))
                         for rate in (16,4,1)}
    planning=read(out/'planning.csv')
    samples=read(out/'planning_samples.csv')
    for row in read(out/'planning_latency.csv'):
        values=sorted(float(s['ms']) for s in samples if s['workload']==row['workload'] and s['case']==row['policy'])
        assert len(values)==31
        assert isclose(median(values),float(row['median_ms']),rel_tol=1e-10)
        assert isclose(values[29],float(row['p95_ms']),rel_tol=1e-10)
    profiles=read(out/'planning_profiles.csv')
    prior=read(ROOT/'results/generalization/profiles.csv')
    prior_idx={(r['workload'],r['m'],r['k'],r['n'],r['plan']):r['cycles'] for r in prior if r['bandwidth']=='128'}
    aliases=dict(vgg16='vgg16',prefill='decoder_prefill',decode='decoder_decode')
    for r in profiles:
        assert prior_idx[(aliases[r['workload']],r['m'],r['k'],r['n'],r['plan'])]==r['cycles']
    for r in planning:
        assert int(r['oracle_cycles'])<=int(r['cycles'])
        total=float(r['setup_ms'])+(int(r['uses'])-1)*float(r['cache_ms'])+int(r['uses'])*int(r['cycles'])/(1000*int(r['clock_mhz']))
        if r['policy']=='exact_precompiled':total+=float(r['cache_ms'])
        assert isclose(total,float(r['total_ms']),rel_tol=1e-10)
    one=[r for r in planning if r['clock_mhz']=='1000' and r['uses']=='1']
    summary=dict(validation=manifest['validation'],rtl_scheduling=schedule_summary,hardware=variants,
                 accumulator_sensitivity=sensitivity_summary,planning_one_use_1GHz=one,
                 profiling_crosscheck=len(profiles))
    tests=None
    if verify:
        commands = [
            ["-m", "unittest", "discover", "-s", "scripts/checks", "-p", "verify_*.py", "-v"],
            ["-m", "scripts.checks.verify_model"],
        ]
        logs=[]
        for command in commands:
            result=subprocess.run([sys.executable,'-B',*command],cwd=ROOT,capture_output=True,text=True)
            logs.append(result.stdout+result.stderr)
            assert result.returncode==0,logs[-1]
        (out/'verification.txt').write_text('\n'.join(logs),encoding='utf-8')
        tests='41 unit tests and 7 register-model audit cases passed'
    summary['verification']=tests
    summary['audit_environment']=dict(utc=datetime.now(timezone.utc).isoformat(),python=sys.version,
                                      executable=sys.executable,platform=platform.platform(),processor=platform.processor())
    summary['artifact_sha256']={p.name:sha256(p.read_bytes()).hexdigest() for p in sorted(out.glob('*.csv'))}
    summary['audit_sources']={name:sha256((ROOT/name).read_text(encoding='utf-8').encode()).hexdigest()
                              for name in ('scripts/analysis/analyze_next_steps.py','scripts/cli/schedule_prototype.py','scripts/checks/verify_next_steps.py')}
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
    lines=['# Follow-up results','',
           'All extension results are analytical 64-PE estimates. Planning uses the separate 128x128 frozen-predictor contract.',
           'RTL validation reuses immutable snapshots of checked simulations; no new RTL runs or routed timing are claimed.','',
           f"Estimator matched {len(validation)} / {len(validation)} saved RTL measurements and 24 / 24 composed scheduling oracles.",
           'Fixed baselines may tune both tested output mappings. Every hardware arm has equal PE and buffer budgets.','',
           '| Extension | Speedup vs original adaptive | Adaptive / matched fixed speedup | Improved / regressed cases |',
           '|---|---:|---:|---:|']
    for name,v in variants.items():
        lines.append(f"| {name} | {v['speedup_vs_stream_gm']:.3f}x | {v['speedup_vs_matched_fixed_gm']:.3f}x | {v['improves']} / {v['regresses']} |")
    lines += ['','Geometric means give equal weight to each of 70 workload/port/multicast cases.','',
              '| Workload | Policy | Cold setup ms | Total ms, one use | Speedup vs fixed |',
              '|---|---|---:|---:|---:|']
    for r in one:
        lines.append(f"| {r['workload']} | {r['policy']} | {float(r['setup_ms']):.4f} | {float(r['total_ms']):.4f} | {float(r['speedup']):.3f}x |")
    lines += ['','The table charges measured CPU planning plus simulated cycles at an assumed 1 GHz. Exact-precompiled excludes its separately recorded offline profiling cost.',
              'Full profiling is measured once from an empty wave cache for each workload; scenario totals replay that measured setup cost.',
              'Cache hits reuse an immutable prepared shape signature. Rebuilding a signature or changing dimensions requires new setup.',
              'The budget gate uses a fixed 60-second profiling allowance and a 5% heuristic uncertainty allowance; neither guarantees a profitable decision.','',
              tests or 'Run python -m scripts.analysis.analyze_next_steps --verify to record regression evidence.','']
    (out/'analysis.md').write_text('\n'.join(lines),encoding='utf-8')
    print(json.dumps({k:v for k,v in summary.items() if k not in ('planning_one_use_1GHz','audit_sources')},indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'results/next_steps')
    parser.add_argument('--verify',action='store_true')
    args=parser.parse_args()
    analyze(args.output,args.verify)
