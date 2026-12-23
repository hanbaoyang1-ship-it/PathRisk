"""Independent tests; default requires the real public highspy backend.
Local --allow-missing-highspy tests algorithm orchestration with a test-only
SciPy master; it CANNOT certify the native persistent integration.
"""
import sys,time,argparse,importlib.util
from types import SimpleNamespace
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"stage10"));sys.path.insert(0,str(HERE.parent))
if sys.platform=="win32":
    import types
    sys.modules.setdefault("resource",types.ModuleType("resource"))
import numpy as np
from scipy.sparse import eye,hstack
from baselines import Obs,enumerate_paths,explicit,cg,Entropy,Columns,lp,audit
from improved import cg_persistent,PersistentMaster,VectorEntropy
from collections import defaultdict

class TestMaster:
    """TEST ONLY: independent SciPy RMP, no claim of persistent basis."""
    def __init__(self,obs,limits):
        self.obs=obs;self.cols=Columns(obs,limits["cg_max_nnz"]);self.keys=set()
        self.sign=0;self.phase="phase1";self.basis_valid_solves=0
    def add(self,paths):
        for p in paths:
            if p not in self.keys and self.cols.add(p):self.keys.add(p)
    def set_phase(self,phase,sign):self.phase=phase;self.sign=sign
    def solve(self,deadline):
        A=self.cols.matrix();c=self.cols.c()*self.sign
        phase1=self.phase=="phase1"
        if phase1:
            I=eye(self.obs.shape,format="csc");AA=hstack([A,I,-I],format="csc")
            cc=np.r_[c,np.ones(2*self.obs.shape)]
        else:AA=A;cc=c
        t=time.monotonic();res=lp(cc,AA,self.obs.rhs,deadline)
        if not res.success:return {"status":"rmp_failed","solver_message":str(res.message)},None,None
        f=res.x[:A.shape[1]]
        eq,neg=audit(AA,self.obs.rhs,res.x);rq,_=audit(A,self.obs.rhs,f)
        return {"status":"optimal","eq_res_scaled":eq,"real_eq_res_scaled":rq,"neg_res_scaled":neg,
                "artificial_l1_scaled":float(np.sum(np.abs(res.x[A.shape[1]:]))),
                "objective_scaled":float(res.fun),"simplex_iterations":int(res.nit),"rmp_s":time.monotonic()-t},f,res.eqlin.marginals
    def independent_audit(self,f):return audit(self.cols.matrix(),self.obs.rhs,f)

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--allow-missing-highspy",action="store_true");args=ap.parse_args()
    have=importlib.util.find_spec("highspy") is not None
    if not have and not args.allow_missing_highspy:raise SystemExit("Install highspy==1.11.0, then rerun this selftest")
    factory=PersistentMaster if have else TestMaster
    # Multiple origins share a suffix; an intermediate destination is also pass-through.
    u=np.array([0,0,1,2,3,3,4]);v=np.array([1,2,3,3,4,5,5])
    n=SimpleNamespace(u=u,v=v,m=7,n=6,nr=2,origins=np.array([0,1]),z=6)
    adj={i:[] for i in range(6)}
    for e,(i,j) in enumerate(zip(u,v)):adj[int(i)].append((e,int(j)))
    adj2={i:adj[i] for i in (1,3,4,5)}
    g=SimpleNamespace(n=n,groups={"full":[(0,0,{4,5},list(range(6)),adj,6),
                  (1,1,{4,5},[1,3,4,5],adj2,3)]},counts={"full":9})
    allp=list(enumerate_paths(g,SimpleNamespace(kind="OD_LINK"),time.monotonic()+5))
    assert len(allp)==9
    x=np.zeros(7,dtype=np.int64);weights=defaultdict(int);turns=defaultdict(int);windows=defaultdict(int)
    for j,(k,d,p) in enumerate(allp):
        f=1+j%3;weights[k,d]+=f
        for e in p:x[e]+=f
        for a,b in zip(p,p[1:]):turns[a,b]+=f
        for i in range(len(p)-2):windows[p[i:i+3]]+=f
    Q=sum(weights.values());ref=[(k,p,1) for k,d,p in allp[:2]]
    limits={"max_paths":100,"max_nnz":10000,"build_seconds":10.,"lp_seconds":10.,
       "cg_seconds":30.,"cg_iterations":100,"cg_max_cols":100,"cg_max_nnz":10000,
       "meue_seconds":30.,"meue_iterations":900,"meue_link_tol_pp":1e-6,"old_meue_link_tol_pp":1e-4}
    for mode,patterns,counts in [("OD_LINK",[],[]),("ANON_TURN",sorted(turns),[turns[p] for p in sorted(turns)]),
         ("WIN32",sorted(windows),[windows[p] for p in sorted(windows)])]:
        obs=Obs(g,x,weights,Q,2,4,mode,patterns,[c*10000/Q for c in counts])
        truth=explicit(obs,limits);result=cg_persistent(obs,ref,n,limits,master_factory=factory)
        assert truth["status"]==result["status"]=="optimal",(mode,truth,result)
        assert max(abs(truth[k]-result[k]) for k in ("lp_lo_pp","lp_hi_pp"))<1e-7,(mode,truth,result)
        assert result["phase1"]["independent_eq_scaled"]<=2e-7
        if have: assert result["basis_valid_solves"]>0,"HiGHS basis not retained"
        print("PASS",mode,"range",truth["lp_lo_pp"],truth["lp_hi_pp"],"CG iterations",len(result["history"]),"valid basis before solves",result["basis_valid_solves"])
    scalar=Entropy(g,x,weights,Q);vec=VectorEntropy(g,x,weights,Q)
    rng=np.random.default_rng(2026)
    for i in range(12):
        lam=rng.normal(size=7)*(i+1)
        a=scalar.evaluate(lam);b=vec.evaluate(lam)
        for aa,bb in zip(a,b):assert np.max(np.abs(np.asarray(aa)-np.asarray(bb)),initial=0)<1e-11,(i,aa,bb)
        for j in range(7):
            step=np.zeros(7);step[j]=1e-6
            fd=(vec.evaluate(lam+step)[0]-vec.evaluate(lam-step)[0])/2e-6
            assert abs(fd-b[1][j])<1e-7
    # Fit a known global logit model from a nonzero warm start.
    true_lambda=np.array([.8,-.2,.2,-.3,.5,-.2,-.7]);pred=vec.evaluate(true_lambda)[2]
    v2=VectorEntropy(g,pred*Q,weights,Q)
    r,lam=v2.fit_warm(limits,np.ones(7)*.1)
    assert r["status"] in ("converged_and_residual_pass","strict_residual_pass_only"),r
    assert abs(v2.risk(lam,2,4)-v2.risk(true_lambda,2,4))<1e-4,r
    print("PASS vector/scalar MEUE, gradient finite differences, warm fit",r["status"],r["selected_link_max_abs_pp"])
    if have:print("ALL STAGE10.1 SELFTESTS PASS (real persistent HiGHS)")
    else:print("ALGORITHM TESTS PASS; native highspy unavailable, server selftest REQUIRED")
if __name__=="__main__":main()
