"""Clock formula regression and native HiGHS repeat-solve test."""
import argparse,importlib.util,sys,time
from types import SimpleNamespace
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/"stage10"));sys.path.insert(0,str(ROOT/"stage10_1"))
if sys.platform=="win32":
    import types
    sys.modules.setdefault("resource",types.ModuleType("resource"))
import numpy as np
from collections import defaultdict
from baselines import Obs,enumerate_paths,explicit,Budget
from improved import cg_persistent
from timer_fix import CorrectedMaster,cumulative_limit

def clock_test():
    assert cumulative_limit(300,300)==600
    assert abs(cumulative_limit(293.7,301.2)-594.9)<1e-10
    assert cumulative_limit(0,600)==600
    try:cumulative_limit(300,0)
    except Budget:pass
    else:raise AssertionError("expired deadline accepted")
    # Simulated persistent clock: verify corrected method passes cumulative
    # rather than remaining-only limit and detects a premature solver stop.
    class FakeHighs:
        def __init__(self):self.clock=300.;self.option=None
        def getRunTime(self):return self.clock
        def setOptionValue(self,k,v):self.option=v;return 0
        def getBasis(self):return SimpleNamespace(valid=True)
        def run(self):self.clock+=.1;return 0
        def getModelStatus(self):return 1  # time limit
        def getInfo(self):return SimpleNamespace(simplex_iteration_count=0)
    master=CorrectedMaster.__new__(CorrectedMaster)
    master.h=FakeHighs();master.hs=SimpleNamespace(HighsStatus=SimpleNamespace(kError=-1),
        HighsModelStatus=SimpleNamespace(kOptimal=0,kTimeLimit=1))
    master.basis_valid_solves=0
    rec,_,_=master.solve(time.monotonic()+300)
    assert 599.9<master.h.option<=600.001
    assert rec["status"]=="premature_solver_time_limit" and rec["early_time_limit"]
    assert rec["clock_budget_formula_error_s"]<1e-8
    assert rec["highs_clock_before_s"]==300.
    print("PASS cumulative budget and premature-limit diagnostic (simulated clock)")

def native_test():
    u=np.array([0,0,1,2,3,3,4]);v=np.array([1,2,3,3,4,5,5])
    n=SimpleNamespace(u=u,v=v,m=7,n=6,nr=1,origins=np.array([0]),z=6)
    adj={i:[] for i in range(6)}
    for e,(i,j) in enumerate(zip(u,v)):adj[int(i)].append((e,int(j)))
    g=SimpleNamespace(n=n,groups={"full":[(0,0,{4,5},list(range(6)),adj,6)]},counts={"full":6})
    allp=list(enumerate_paths(g,SimpleNamespace(kind="OD_LINK"),time.monotonic()+5))
    x=np.zeros(7,dtype=np.int64);weights=defaultdict(int);turns=defaultdict(int);windows=defaultdict(int)
    for j,(k,d,p) in enumerate(allp):
        f=1+j%3;weights[k,d]+=f
        for e in p:x[e]+=f
        for a,b in zip(p,p[1:]):turns[a,b]+=f
        for i in range(len(p)-2):windows[p[i:i+3]]+=f
    Q=sum(weights.values());ref=[(k,p,1) for k,d,p in allp[:2]]
    limits={"max_paths":100,"max_nnz":10000,"build_seconds":10.,"lp_seconds":10.,
       "cg_seconds":20.,"cg_iterations":100,"cg_max_cols":100,"cg_max_nnz":10000}
    for mode,pats,counts in [("OD_LINK",[],[]),("ANON_TURN",sorted(turns),[turns[p] for p in sorted(turns)]),
          ("WIN32",sorted(windows),[windows[p] for p in sorted(windows)])]:
        obs=Obs(g,x,weights,Q,2,4,mode,pats,[c*10000/Q for c in counts])
        truth=explicit(obs,limits);r=cg_persistent(obs,ref,n,limits,master_factory=CorrectedMaster)
        assert truth["status"]==r["status"]=="optimal",(mode,truth,r)
        assert max(abs(truth[k]-r[k]) for k in ("lp_lo_pp","lp_hi_pp"))<1e-7
        h=r["history"]
        assert len(h)>=3 and r["basis_valid_solves"]>0
        assert all(v["clock_budget_formula_error_s"]<1e-8 and not v["clock_nonmonotonic"] and not v.get("early_time_limit",False) for v in h)
        assert all(abs(v["highs_time_limit_s"]-v["highs_clock_before_s"]-v["wall_remaining_before_s"])<1e-8 for v in h)
        assert any(v["highs_clock_before_s"]>0 for v in h),"solver cumulative clock never advanced"
        print("PASS native",mode,"exact LP comparison",len(h),"calls","warm basis",r["basis_valid_solves"],
              "first clock",h[0]["highs_clock_before_s"],"last clock",h[-1]["highs_clock_after_s"])
    print("ALL STAGE10.2 SELFTESTS PASS (real persistent HiGHS)")

def main():
    p=argparse.ArgumentParser();p.add_argument("--allow-missing-highspy",action="store_true");args=p.parse_args()
    clock_test()
    if importlib.util.find_spec("highspy") is None:
        if args.allow_missing_highspy:print("LOCAL CLOCK TEST PASSED; server native selftest REQUIRED")
        else:raise SystemExit("highspy missing; install original highspy==1.11.0")
    else:native_test()
if __name__=="__main__":main()

