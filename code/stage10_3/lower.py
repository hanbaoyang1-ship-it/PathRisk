"""Stage 9E: independently verified rational non-identifiability witnesses.

Run beside the original Stage 9D source files. The reference world is implicit:
the origin-specific Markov process on the frozen DAG, NOT a greedy path split.
Its product-state arc flows need not be enumerated as individual routes. Integer
forward floors lower-bound their true rational masses. A sparse signed flow
perturbation is recovered by LP, rationalized, then independently checked against
state conservation, OD, links, local sensors, nonnegativity and (R2) frozen cost.
No positive lower bound is reported unless exact checks pass.
"""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[key] = '1'
import argparse
import csv
import hashlib
import json
import math
import time
import warnings
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix, csr_matrix, hstack, vstack
from traffic_core import Network, require, atomic_json, sha256
from precision import UNIT, PRICE, audit, full_graph, rat, unrat
from dual_bundle import MultiAutomaton, legal_windows
from fixed_core import (MARKOV_M, dimensionless_price_info, exact_markov_turns_and_windows,
                          select_blind_legal_windows_v2, _scale_interval)
from primal_witness import sparse_rationalize_null

VERSION = '9E.1'
THRESHOLD = Fraction(1, 100000)
R2 = 'R2_1pct_UE'
OUT_MODES = ('od_link', 'anon_turn', 'win32')


def read_json(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))


def symmetric_margins(lo, hi, delta):
    """Conservative signed perturbation interval about ANY true mean in [lo,hi]/M."""
    lo2, hi2 = _scale_interval((lo, hi), delta)
    return Fraction(lo2-lo, MARKOV_M), Fraction(hi2-hi, MARKOV_M)


def make_problem(n, z, a, b, mode, patterns=(), noise=False):
    """Create the full origin/product DAG, deterministic arc keys and base lower floors.

    Positive or zero Markov support arcs are both present, subject to the same
    frozen positive-link and (for turn) positive-turn support as Stage 9D.
    Product nodes are (origin idx, physical node, automaton state, target mask).
    Exit arcs carry OD and risk; fixed source injection has zero perturbation.
    """
    q,x,oo,ee,d,w = (z[k] for k in ('q','x','oo','ee','d','w'))
    require(np.array_equal(audit(n,q,oo,ee,d,w), x), 'snapshot integer audit mismatch')
    require(mode in OUT_MODES and 0 <= a < n.m and 0 <= b < n.m and a != b, 'invalid mode/pair')
    patterns = tuple(tuple(map(int,p)) for p in patterns) if mode == 'win32' else ()
    legal_windows(n,patterns,a,b)
    g = full_graph(n,q,oo,ee,d,x)
    Q = int(q.sum())
    tlo,thi,wlo,whi = exact_markov_turns_and_windows(n,q,oo,ee,w,patterns)
    ac = MultiAutomaton(patterns) if patterns else None
    # For a fixed OD matrix the reference excess cost is S_dim. All cost
    # increments can be accumulated on physical edge columns alone.
    cdim,shortest,Sdim,_ = dimensionless_price_info(n,g,q,x) if noise else (None,None,0,None)
    delta_ue = max(int(Sdim), math.ceil(Fraction(1,10000)*sum(int(x[e])*cdim[e] for e in range(n.m)))) if noise else 0
    bounds = {}
    def set_bound(k,lo=0,hi=0):
        bounds[k] = (None if lo is None else Fraction(lo), None if hi is None else Fraction(hi))
    for e in np.flatnonzero(x>0):
        e=int(e)
        set_bound(('link',e), *symmetric_margins(int(x[e])*MARKOV_M,int(x[e])*MARKOV_M,0.01 if noise else 0))
    if mode=='anon_turn':
        for t in sorted(tlo):set_bound(('turn',*map(int,t)),*symmetric_margins(tlo[t],thi[t],0.01 if noise else 0))
    if mode=='win32':
        for j in range(len(patterns)):set_bound(('win',j),*symmetric_margins(wlo[j],whi[j],0.01 if noise else 0))
    if noise:set_bound(('cost',),None,int(delta_ue-Sdim))
    origin_flow = [dict() for _ in range(n.nr)]
    incoming = [defaultdict(int) for _ in range(n.nr)]
    for k,e,f in zip(oo.tolist(),ee.tolist(),w.tolist()):
        k,e,f=int(k),int(e),int(f)
        if f>0:
            origin_flow[k][e]=f
            incoming[k][int(n.v[e])]+=f
    # Each column is (stable key, exact integer lower bound on Markov arc mass,
    # tuple of (constraint key, integer coefficient), risk coefficient).
    cols=[]
    for k,o,terms,order,adj,_ in g.groups['full']:
        k,o=int(k),int(o)
        oq=int(q[o].sum())
        mass={o:{(-1 if mode=='anon_turn' else 0,0):oq}}
        for u0 in order:
            u=int(u0); states=mass.pop(u,None)
            if states is None: continue
            T=oq if u==o else int(incoming[k][u])
            for (s,bm),mu_floor in sorted(states.items()):
                sk=('state',k,u,s,bm);set_bound(sk)
                if u in terms:
                    qod=int(q[o,u]);odkey=('od',k,u);set_bound(odkey)
                    floor=mu_floor*qod//T if T else 0
                    cols.append(((k,u,s,bm,-1),floor,((sk,1),(odkey,1)),int(bm==3)))
                for e0,v0 in sorted(adj.get(u,())):
                    e,v=int(e0),int(v0)
                    if mode=='anon_turn':
                        if s>=0 and (s,e) not in tlo: continue
                        ns=e; hits=(('turn',s,e),) if s>=0 else ()
                    elif ac is not None:
                        ns,ix=ac.step(s,e); hits=tuple(('win',int(j)) for j in ix)
                    else: ns=0;hits=()
                    nb=bm | (1 if e==a else 0) | (2 if e==b else 0)
                    nk=('state',k,v,ns,nb);set_bound(nk)
                    f=int(origin_flow[k].get(e,0))
                    floor=mu_floor*f//T if T else 0
                    nxt=mass.setdefault(v,{})
                    nxt[(ns,nb)]=nxt.get((ns,nb),0)+floor
                    terms_col=[(sk,1),(nk,-1),(('link',e),1)]
                    terms_col.extend((key,1) for key in hits)
                    if noise:terms_col.append((('cost',),int(cdim[e])))
                    cols.append(((k,u,s,bm,e),floor,tuple(terms_col),0))
    require(len(cols)==len({c[0] for c in cols}), 'duplicate product arc key')
    return SimpleNamespace(cols=cols,bounds=bounds,Q=Q,delta_ue_int=delta_ue,Sdim=Sdim,
                           patterns=patterns,mode=mode,noise=noise,a=a,b=b)


def exact_check(problem, witness):
    """Solver-independent check: untrusted sparse signed entries, exact Fraction sums.

    The reference product flow is certified feasible by the audited origin flow
    and Markov transition law; its floor is a conservative bound for every arc.
    A valid perturbation therefore induces another nonnegative path flow.
    """
    cmap={c[0]:c for c in problem.cols}
    sums=defaultdict(Fraction); seen=set(); dr=Fraction(0)
    for key_raw,val_raw in witness:
        key=tuple(key_raw)
        require(len(key)==5 and all(type(v)==int for v in key), 'invalid product key')
        require(key in cmap and key not in seen, 'unknown/duplicate product key')
        seen.add(key)
        _,base,terms,r=cmap[key]
        v=unrat(val_raw)
        require(base+v>=0, 'negative Markov-plus-delta arc flow')
        for k,coef in terms:sums[k]+=coef*v
        dr+=r*v
    for k,(lo,hi) in problem.bounds.items():
        s=sums.get(k,Fraction(0))
        require((lo is None or s>=lo) and (hi is None or s<=hi), 'violated exact constraint '+str(k))
    return Fraction(100,problem.Q)*dr


def build_lp(problem):
    """Sparse numeric proposal matrix. Exact checker never relies on this matrix."""
    eqkeys=[]; ubkeys=[]
    for k,(lo,hi) in problem.bounds.items():
        if lo==hi==0:eqkeys.append(k)
        else:ubkeys.append(k)
    em={k:i for i,k in enumerate(eqkeys)};um={k:i for i,k in enumerate(ubkeys)}
    er=[];ec=[];ev=[];ur=[];uc=[];uv=[]
    for j,(_,_,terms,_) in enumerate(problem.cols):
        for k,coef in terms:
            if k in em:er.append(em[k]);ec.append(j);ev.append(coef)
            else:ur.append(um[k]);uc.append(j);uv.append(coef/PRICE if k[0]=='cost' else coef)
    N=len(problem.cols)
    E=coo_matrix((ev,(er,ec)),shape=(len(em),N),dtype=float).tocsr()
    U=coo_matrix((uv,(ur,uc)),shape=(len(um),N),dtype=float).tocsr()
    fac=1e6/problem.Q
    rows=[];rhs=[]
    for j,k in enumerate(ubkeys):
        lo,hi=problem.bounds[k];s=PRICE if k[0]=='cost' else 1
        if hi is not None:rows.append(U[j]);rhs.append(float(hi/s)*fac)
        if lo is not None:rows.append(-U[j]);rhs.append(-float(lo/s)*fac)
    B=vstack(rows,format='csr') if rows else csr_matrix((0,N))
    return E,B,np.array(rhs,dtype=float)


def scale_to_original_constraints(problem, delta):
    """Shrink rational proposal if needed to enforce all nonzero interval margins."""
    sums=defaultdict(Fraction)
    for j,d in delta.items():
        for k,c in problem.cols[j][2]:sums[k]+=c*d
    alpha=Fraction(1)
    for k,(lo,hi) in problem.bounds.items():
        v=sums.get(k,Fraction(0))
        if hi is not None and v>hi:
            if v<=0:return {}
            alpha=min(alpha,hi/v)
        if lo is not None and v<lo:
            if v>=0:return {}
            alpha=min(alpha,lo/v)
    return {j:d*alpha for j,d in delta.items() if d*alpha}


def find_witness(problem, lp_width_pp, lp_time=30.0, max_support=3000):
    """L1-sparse feasibility searches at large and threshold-level risk changes."""
    st=time.monotonic();E,B,bu=build_lp(problem);N=len(problem.cols)
    r=np.array([c[3] for c in problem.cols],dtype=float)
    floors=[c[1] for c in problem.cols]
    f=1e6/problem.Q
    cap=np.array(floors,dtype=float)*f
    # d=p-m, min ||d||_1. Negative perturbation uses only provably available mass.
    Aeq=hstack((E,-E),format='csr')
    A0=hstack((B,-B),format='csr')
    obj=np.ones(2*N);bd=np.column_stack((np.zeros(2*N),np.r_[np.full(N,np.inf),cap]))
    attempts=[];best={1:(Fraction(0),[]),-1:(Fraction(0),[])}
    # If one direction is impossible, allow the other. Smaller requested changes
    # lead to very sparse supports, often much easier to rationalize than full optima.
    targets=list(dict.fromkeys((max(2e-5,min(float(lp_width_pp)*0.20,0.10)),2e-5)))
    for target in targets:
        for sign in (1,-1):
            if abs(best[sign][0])>=THRESHOLD:continue
            t0=time.monotonic()
            goal=csr_matrix(np.r_[-sign*r,sign*r].reshape(1,-1))
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore",message="Unrecognized options detected.*threads")
                lp=linprog(obj,A_ub=vstack((A0,goal),format='csr'),b_ub=np.r_[bu,-target*10000],
                           A_eq=Aeq,b_eq=np.zeros(E.shape[0]),bounds=bd,method='highs',
                           options={'time_limit':lp_time,'threads':1,'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
            info={'sign':sign,'target_pp':target,'lp_status':int(lp.status),'lp_message':str(lp.message),'seconds':round(time.monotonic()-t0,3)}
            attempts.append(info)
            if not lp.success:continue
            d=lp.x[:N]-lp.x[N:]
            info['support']=int(np.count_nonzero(np.abs(d)>1e-9))
            delta,_,ok=sparse_rationalize_null(E,d,floors,r,problem.Q,tol=1e-9,max_nc=max_support)
            info['rationalized']=bool(ok)
            if not ok or not delta:continue
            delta=scale_to_original_constraints(problem,delta)
            wit=[[list(problem.cols[j][0]),rat(v)] for j,v in sorted(delta.items())]
            gain=exact_check(problem,wit)
            info['exact_gain_pp']=rat(gain)
            if sign*gain>sign*best[sign][0]:best[sign]=(gain,wit)
        # Existence certificate is enough; no claim of a tight interval.
        if best[1][0]-best[-1][0]>THRESHOLD:break
    low=best[1][0]-best[-1][0]
    return dict(status='certified_open' if low>THRESHOLD else 'unresolved',
                exact_lower_pp=rat(low),positive_witness=best[1][1],negative_witness=best[-1][1],
                attempts=attempts,product_cols=N,equality_rows=E.shape[0],seconds=round(time.monotonic()-st,3))


