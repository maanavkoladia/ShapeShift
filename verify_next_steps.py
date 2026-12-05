"""Numerical, timing, resource, and policy tests for the isolated follow-up."""
from itertools import product
from random import Random
import unittest

from systolic import Config, Gemm, Simulator
from systolic.budget_planner import BudgetPlanner, PreparedRequest, quick_path, quick_schedule, path_cycles
from systolic.scheduler import greedy_plans
from systolic.rtl_cost import GEOMETRIES, Options, beats, estimate, rounds, serve, serve_final


class TimingTests(unittest.TestCase):
    def test_output_beats_against_register_trace(self):
        rng=Random(2026)
        for R,C in ((8,8),(4,8),(8,4),(4,4)):
            for _ in range(12):
                m,k,n=rng.randint(1,16),rng.randint(1,R),rng.randint(1,C)
                trace=[]
                Simulator(Config(R,C,m)).run(Gemm(m,k,n),None,None,trace.append)
                self.assertEqual(beats(((0,0,m,0,n),),R),tuple(r['partial_outputs'] for r in trace))

    def test_sink_against_clock_by_clock_reference(self):
        rng=Random(2)
        for rate in (1,2,4,8,16):
            for _ in range(30):
                pattern=[rng.randrange(17) for _ in range(30)]
                credit=rng.randrange(17)
                expected_credit=credit
                elapsed=0
                for count in pattern:
                    while True:
                        elapsed+=1
                        expected_credit=min(16,expected_credit+rate)
                        if expected_credit>=count:
                            expected_credit-=count
                            break
                self.assertEqual(serve(pattern,rate,credit),(elapsed,expected_credit))

    def test_final_forwarding_against_two_clocked_sinks(self):
        rng=Random(89)
        for rate,arate in product((1,4,16),repeat=2):
            pattern=tuple(rng.randrange(17) for _ in range(120))
            credit,acredit,elapsed=3,7,0
            for words in pattern:
                while True:
                    elapsed+=1
                    credit=min(16,credit+rate)
                    acredit=min(16,acredit+arate)
                    if min(credit,acredit)>=words:
                        credit-=words
                        acredit-=words
                        break
            self.assertEqual(serve_final(pattern,rate,3,arate,7),(elapsed,credit,acredit))
        for mode in GEOMETRIES:
            base=estimate((7,3,5),mode,options=Options())
            forwarded=estimate((7,3,5),mode,options=Options(accumulate=True,stream_final=True))
            self.assertEqual(base['cycles'],forwarded['cycles'])

    def test_tiled_numeric_accumulation_and_budgets(self):
        rng=Random(382)
        for _ in range(12):
            M,K,N=(rng.randint(1,d) for d in (21,19,17))
            a=[[rng.randint(-128,127) for _ in range(K)] for _ in range(M)]
            b=[[rng.randint(-128,127) for _ in range(N)] for _ in range(K)]
            expected=[[sum(a[i][k]*b[k][j] for k in range(K)) for j in range(N)] for i in range(M)]
            for mode,mapping,db in product(GEOMETRIES,('balanced','python'),(False,True)):
                R,C,_,_=GEOMETRIES[mode]
                actual=[[0]*N for _ in range(M)]
                seen=set()
                for group in rounds((M,K,N),mode,mapping,db):
                    self.assertLessEqual(sum(m*R for _,_,m,_,_ in group)*(2 if db else 1),128)
                    self.assertLessEqual(sum(m*n for _,_,m,_,n in group),256)
                    for _,m0,m,n0,n in group:
                        for i in range(m0,m0+m):
                            for j in range(n0,n0+n):
                                self.assertNotIn((i,j),seen)
                                seen.add((i,j))
                        for k0 in range(0,K,R):
                            k=min(R,K-k0)
                            aa=[r[k0:k0+k] for r in a[m0:m0+m]]
                            bb=[r[n0:n0+n] for r in b[k0:k0+k]]
                            tile=Simulator(Config(R,C,m)).run(Gemm(m,k,n),aa,bb)['output']
                            for i in range(m):
                                for j in range(n):actual[m0+i][n0+j]+=tile[i][j]
                self.assertEqual(actual,expected)
                for acc in (False,True):
                    result=estimate((M,K,N),mode,mapping,Options(2,2,True,acc,db))
                    self.assertEqual(result['macs'],M*K*N)
                    self.assertEqual(result['result_words'],M*N if acc else M*N*((K+R-1)//R))

    def test_important_hardware_cases(self):
        for mode in GEOMETRIES:
            a=estimate((16,64,8),mode,options=Options(16,1,True))
            b=estimate((16,64,8),mode,options=Options(16,1,True,True))
            self.assertLess(b['result_words'],a['result_words'])
            self.assertLess(b['cycles'],a['cycles'])
        single=estimate((1,1,1),options=Options(2,8,True))
        buffered=estimate((1,1,1),options=Options(2,8,True,False,True))
        self.assertEqual(single['cycles'],buffered['cycles'])
        self.assertEqual(buffered['hidden_load'],0)


class BudgetTests(unittest.TestCase):
    def test_prepared_request_and_greedy_equivalence(self):
        rng=Random(82)
        for _ in range(40):
            table={s:{p:rng.randint(1,900) for p in ('combined','split_rows','split_four/k2')} for s in range(7)}
            shapes=tuple(rng.randrange(7) for _ in range(100))
            self.assertEqual(quick_path(shapes,table),greedy_plans([table[s] for s in shapes],16))
            path,cost,fixed=quick_schedule(shapes,table)
            self.assertEqual(cost,path_cycles(shapes,table,path))
            self.assertEqual(fixed,path_cycles(shapes,table,('combined',)*len(shapes)))
            self.assertEqual(hash(PreparedRequest(shapes)),hash(shapes))
            self.assertEqual(PreparedRequest(shapes),PreparedRequest(shapes))

    def test_gates_charge_callbacks_and_cache(self):
        calls=[]
        def heuristic(s):return {'combined':1000000,'split_four':500000}
        def neural(s):
            calls.append('neural')
            return {'combined':1000000,'split_four':400000}
        def profile(shapes):
            calls.append('profile')
            return {s:{'combined':1000000,'split_four':300000} for s in shapes}
        planner=BudgetPlanner(heuristic,neural,profile,neural_ms=.1,profile_ms=10,maxsize=1)
        self.assertEqual(planner.plan((1,),expected_uses=1)[1],'heuristic')
        self.assertEqual(calls,[])
        self.assertEqual(planner.plan((1,),expected_uses=10)[1],'neural')
        self.assertEqual(calls,['neural'])
        self.assertEqual(planner.plan((1,),expected_uses=1000)[1],'profile')
        self.assertEqual(planner.plan((1,),expected_uses=1000)[1],'cache')
        self.assertEqual(calls,['neural','profile'])
        self.assertEqual(len(planner.cache),1)
        self.assertNotEqual(planner.plan((1,),expected_uses=1000,initial='split_four')[1],'cache')

    def test_invalid_inputs(self):
        for shape in ((0,2,3),(-1,2,3),(1,2.5,3)):
            with self.assertRaises(ValueError):estimate(shape)
        with self.assertRaises(ValueError):Options(result_rate=0)
        with self.assertRaises(ValueError):BudgetPlanner(None,None,None,neural_ms=-1,profile_ms=1)


if __name__=='__main__':unittest.main()
