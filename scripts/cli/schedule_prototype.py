"""Choose modes/mappings with the independent prototype result-port cost model."""
import argparse
import json

from scripts.benchmarks.benchmark_learned import execution_cost
from systolic.fast_scheduler import optimal_plans_fast
from systolic.rtl_cost import GEOMETRIES, Options, estimate


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gemm',nargs=3,type=int,action='append',required=True,metavar=('M','K','N'))
    parser.add_argument('--operand-rate',type=float,default=2)
    parser.add_argument('--result-rate',type=int,default=8)
    parser.add_argument('--multicast',action='store_true')
    parser.add_argument('--accumulate',action='store_true')
    parser.add_argument('--double-buffer',action='store_true')
    parser.add_argument('--stream-final',action='store_true')
    parser.add_argument('--accumulator-rate',type=int,default=16)
    parser.add_argument('--accumulator-latency',type=int,default=0)
    args=parser.parse_args()
    opt=Options(args.operand_rate,args.result_rate,args.multicast,args.accumulate,
                args.double_buffer,args.accumulator_rate,args.accumulator_latency,args.stream_final)
    shapes=tuple(map(tuple,args.gemm))
    tables=[{f'{mode}/{mapping}':estimate(shape,mode,mapping,opt)
             for mode in GEOMETRIES for mapping in ('balanced','python')} for shape in shapes]
    costs=[{p:r['cycles'] for p,r in t.items()} for t in tables]
    path=optimal_plans_fast(costs,1)
    total,changes=execution_cost(path,costs,1)
    fixed=sum(min(v for p,v in t.items() if p.startswith('combined/')) for t in costs)
    print(json.dumps(dict(
        evidence='Analytical estimate; current contract validated against saved RTL, extensions hypothetical',
        switch_accounting='Conservative one cycle per geometry change; no cross-GEMM overlap',
        prototype_pes=64,options=vars(args),cycles=total,fixed_tuned_cycles=fixed,
        speedup=fixed/total,mode_changes=changes,
        schedule=[dict(shape=s,plan=p,**t[p]) for s,p,t in zip(shapes,path,tables)]),indent=2))


if __name__=='__main__':main()
