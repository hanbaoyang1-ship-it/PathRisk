"""Deterministic tests without any TNTP data. Run from Stage9D root."""
import sys, time, math
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
# Stage9D's resource import is Linux-specific; its DP/LP does not use it here.
if sys.platform=="win32":
    import types
    sys.modules.setdefault("resource",types.ModuleType("resource"))
import numpy as np
from baselines import Obs,enumerate_paths,explicit,cg,pricing,Entropy
from stage9d_core import solve_and_certify_general_window,solve_and_certify_general_turn,MARKOV_M
from fractions import Fraction
def pairwise(p): return zip(p,p[1:])
from collections import defaultdict

def main():
    # 2 route prefixes join at node3, then direct or indirect to OD5.
    # OD4 can exit at intermediate destination or continue as OD5.
    u=np.array([0,0,1,2,3,3,4]); v=np.array([1,2,3,3,4,5,5])
    n=SimpleNamespace(u=u,v=v,m=7,n=6,nr=1,origins=np.array([0]),z=6)
    adj={i:[] for i in range(6)}
    for e,(i,j) in enumerate(zip(u,v)): adj[i].append((e,int(j)))
    g=SimpleNamespace(n=n,groups={"full":[(0,0,{4,5},list(range(6)),adj,6)]},counts={"full":6})
    weights={(0,4):2,(0,5):4}; Q=6
    paths=list(enumerate_paths(g,SimpleNamespace(kind="OD_LINK"),time.monotonic()+5))
    assert len(paths)==6 and len(set(paths))==6
    x=np.zeros(7,dtype=np.int64);turns=defaultdict(int);windows=defaultdict(int)
    for k,d,p in paths:
        for e in p:x[e]+=1
        for key in pairwise(p): turns[key]+=1
        for j in range(len(p)-2):windows[p[j:j+3]]+=1
    # Pair 0,4 appears on two paths; max/min under OD/link can be independently optimized.
    a,b=0,4
    limits={"max_paths":100,"max_nnz":10000,"build_seconds":5.,"lp_seconds":5.,
            "cg_seconds":15.,"cg_iterations":50,"cg_max_cols":100,
            "meue_seconds":15.,"meue_iterations":300,"meue_link_tol_pp":1e-5}
    # Intentionally incomplete reference pool, must generate columns in phase I.
    ref=[(k,p,1) for k,d,p in paths[:2]]
    rng=np.random.default_rng(2026)
    for mode,patterns,counts in [("OD_LINK",[],[]),
           ("ANON_TURN",sorted(turns),[turns[p] for p in sorted(turns)]),
           ("WIN32",[(0,2,5),(1,3,4)],[windows[0,2,5],windows[1,3,4]])]:
        obs=Obs(g,x,weights,Q,a,b,mode,patterns,[v*10000/Q for v in counts])
        ex=explicit(obs,limits); col=cg(obs,ref,n,limits)
        assert ex["status"]==col["status"]=="optimal",(mode,ex,col)
        for key in ("lp_lo_pp","lp_hi_pp"): assert abs(ex[key]-col[key])<1e-7,(mode,key,ex,col)
        for sign in (-1,0,1):
            y=rng.normal(size=obs.shape);priced,_=pricing(obs,y,sign,time.monotonic()+5)
            for ij,(rc,p) in priced.items():
                truth=min(sign*obs.column(q)[1]-sum(y[r] for r in obs.column(q)[0])
                          for q in paths if q[:2]==ij and obs.column(q) is not None)
                assert abs(rc-truth)<1e-10,(rc,truth)
        # Independent original compact product-DAG implementation, same integer counts.
        keywords=dict(threshold=Fraction(1,100000),time_limit=5.)
        if mode=="ANON_TURN":
            mp={p:c*MARKOV_M for p,c in zip(patterns,counts)}
            alt,_=solve_and_certify_general_turn(n,g,x,weights,[1]*7,{(0,4):3,(0,5):3},0,Q,a,b,mp,mp,**keywords)
        else:
            ct=[c*MARKOV_M for c in counts]
            alt,_=solve_and_certify_general_window(n,g,x,weights,[1]*7,{(0,4):3,(0,5):3},0,Q,a,b,patterns,ct,ct,**keywords)
        assert alt["status"]=="optimal",alt
        for key in ("lp_lo_pp","lp_hi_pp"):assert abs(ex[key]-alt[key])<1e-7,(mode,key,ex,alt)
        print("PASS",mode,ex["lp_lo_pp"],ex["lp_hi_pp"],"CG rounds",len(col["history"]))
    # A forbidden turn must not enter a priced path.
    forbidden=sorted(set(turns)-{(0,2)})
    ban=Obs(g,x,weights,Q,a,b,"ANON_TURN",forbidden,[0.]*len(forbidden))
    valid=list(enumerate_paths(g,ban,time.monotonic()+5))
    assert len(valid)==3 and all((0,2) not in list(pairwise(p)) for _,_,p in valid)
    r,_=pricing(ban,np.zeros(ban.shape),-1,time.monotonic()+5)
    assert all((0,2) not in list(pairwise(p[-1])) for _,p in r.values())
    assert explicit(Obs(g,x,weights,Q,a,b,"OD_LINK"),limits|{"max_paths":2})["status"]=="path_count_cap_precheck"
    # Uniform entropy: all 6 path weights = 1; nonuniform target: explicit logit
    # model with random edge prices, verify fitted risk against true logit risk.
    e=Entropy(g,x,weights,Q);rec,lam=e.fit(limits)
    assert rec["status"]=="link_residual_pass",rec
    assert abs(e.risk(lam,a,b)-100*sum(a in p and b in p for k,d,p in paths)/6)<1e-9
    lam0=np.array([.8,-.2,.2,-.3,.5,-.2,-.7])
    obj,grad,pred,H=e.evaluate(lam0)
    # finite difference gradient and explicit partition check
    for j in range(7):
        step=np.zeros(7);step[j]=1e-6
        numeric=(e.evaluate(lam0+step)[0]-e.evaluate(lam0-step)[0])/2e-6
        assert abs(numeric-grad[j])<1e-8
    explicit_prob=0
    for ij,q in weights.items():
        pp=[p for k,d,p in paths if (k,d)==ij]
        probs=np.exp([-sum(lam0[i] for i in p) for p in pp]);probs/=sum(probs)
        explicit_prob+=q/Q*sum(pr*(a in p and b in p) for pr,p in zip(probs,pp))
    assert abs(100*explicit_prob-e.risk(lam0,a,b))<1e-10
    e2=Entropy(g,pred*Q,weights,Q)
    rec,lam=e2.fit(limits)
    assert rec["status"]=="link_residual_pass",rec
    assert abs(e2.risk(lam,a,b)-100*explicit_prob)<1e-4,(rec,e2.risk(lam,a,b),100*explicit_prob)
    print("PASS global MEUE: exact uniform, nonuniform explicit logit, finite-difference gradient, residual")
    print("ALL STAGE10 SELFTESTS PASS")

if __name__=="__main__":main()

