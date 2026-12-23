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
from stage9d_core import (MARKOV_M, dimensionless_price_info, exact_markov_turns_and_windows,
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
            lp=linprog(obj,A_ub=vstack((A0,goal),format='csr'),b_ub=np.r_[bu,-target*10000],
                       A_eq=Aeq,b_eq=np.zeros(E.shape[0]),bounds=bd,method='highs',
                       options={'time_limit':lp_time,'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
            info={'sign':sign,'target_pp':target,'lp_status':int(lp.status),'seconds':round(time.monotonic()-t0,3)}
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


def plan(stage9d_out):
    """Freeze 67 D1 unresolved sensor cells and 15 D2 R0-closed/R2-unresolved cells."""
    out=Path(stage9d_out);tasks=[]
    for f in sorted(out.glob('task_d1_markov_privacy/*/result.json')):
        j=read_json(f)
        for mode,rec in [('anon_turn',j['anon_turn']),('win32',j['by_kmin']['0']['win32'])]:
            if unrat(rec['cert_upper_pp'])>=THRESHOLD:
                tasks.append(dict(task='D1',network=j['network'],pair_id=j['pair_id'],a=j['a'],b=j['b'],mode=mode,
                    noise=False,source=str(f.relative_to(out)).replace('\\','/'),source_sha256=sha256(f),
                    old_upper=rec['cert_upper_pp'],lp_width_pp=rec['lp_width_pp']))
    for f in sorted(out.glob('task_d2_noise_ue/*/result.json')):
        j=read_json(f)
        for mode in OUT_MODES:
            if unrat(j['regimes']['R0_exact'][mode]['cert_upper_pp'])<THRESHOLD and unrat(j['regimes'][R2][mode]['cert_upper_pp'])>=THRESHOLD:
                rec=j['regimes'][R2][mode]
                tasks.append(dict(task='D2',network=j['network'],pair_id=j['pair_id'],a=j['a'],b=j['b'],mode=mode,
                    noise=True,source=str(f.relative_to(out)).replace('\\','/'),source_sha256=sha256(f),
                    old_upper=rec['cert_upper_pp'],lp_width_pp=rec['lp_width_pp']))
    require(len(tasks)==82, 'expected frozen 82 Stage 9E targets, got '+str(len(tasks)))
    return tasks


def task_id(t):return '__'.join((t['task'],t['network'],t['pair_id'],t['mode']))


SMOKE_IDS = ('D1__SiouxFalls__s001__anon_turn','D1__Barcelona__s024__anon_turn',
             'D1__SiouxFalls__s004__win32','D1__Winnipeg__s010__win32',
             'D2__Anaheim__s000__anon_turn','D2__Winnipeg__s007__win32')


def load_task(t, data_root, old_out):
    src=old_out/t['source'];require(sha256(src)==t['source_sha256'],'changed Stage 9D result')
    j=read_json(src)
    require((j['network'],j['pair_id'],j['a'],j['b'])==(t['network'],t['pair_id'],t['a'],t['b']), 'target mismatch')
    n=Network(data_root,t['network'])
    sp=old_out/'snapshots'/'ref'/t['network']/'interior'/'snapshot.npz'
    with np.load(sp,allow_pickle=False) as f:z={k:f[k] for k in f.files}
    g=full_graph(n,z['q'],z['oo'],z['ee'],z['d'],z['x'])
    # Independently check the observation-design protocol, not merely saved counts.
    bw=select_blind_legal_windows_v2(n,g,z['q'],z['x'],t['a'],t['b'],K_max=32,max_h=5)
    require([list(p) for p in bw]==j['blind_windows'],'blind selector does not reproduce old result')
    return make_problem(n,z,t['a'],t['b'],t['mode'],bw,t['noise']),sha256(sp)


def job(t,data_root,old_out,out,lp_time,max_support,verify):
    p=out/'cases'/task_id(t)/'result.json'
    problem,snapshot_sha=load_task(t,data_root,old_out)
    if verify:
        d=read_json(p);require(d['target']==t and d['snapshot_sha256']==snapshot_sha,'result contract mismatch')
    else:
        if p.exists():
            d=read_json(p);require(d['target']==t and d['snapshot_sha256']==snapshot_sha,'resume contract mismatch')
        else:
            d=find_witness(problem,t['lp_width_pp'],lp_time,max_support)
            d.update(target=t,snapshot_sha256=snapshot_sha,delta_ue_int=str(problem.delta_ue_int))
            atomic_json(p,d)
    require(int(d['delta_ue_int'])==problem.delta_ue_int,'UE budget mismatch')
    gp=exact_check(problem,d['positive_witness']);gm=exact_check(problem,d['negative_witness'])
    lower=gp-gm
    require(gp>=0 and gm<=0 and lower==unrat(d['exact_lower_pp']),'wrong witness width')
    require(lower<=unrat(t['old_upper']),'lower exceeds saved Stage 9D upper')
    require(d['status']==('certified_open' if lower>THRESHOLD else 'unresolved'),'wrong status')
    print(f"[{'VERIFY' if verify else '9E'}] {task_id(t)} {d['status']} L={float(lower):.9g} U={float(unrat(t['old_upper'])):.9g} ({d['seconds']:.1f}s)",flush=True)
    return dict(id=task_id(t),task=t['task'],network=t['network'],pair_id=t['pair_id'],mode=t['mode'],status=d['status'],
                exact_lower_pp=float(lower),old_upper_pp=float(unrat(t['old_upper'])),lp_width_pp=t['lp_width_pp'],
                capture=float(lower/unrat(t['old_upper'])),seconds=d['seconds'],nnz=len(d['positive_witness'])+len(d['negative_witness']))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root',type=Path,default=Path('/mnt/New_research1/Dataset/TransportationNetworks'))
    p.add_argument('--stage9d-out',type=Path,default=Path('outputs/stage9d_all'))
    p.add_argument('--out',type=Path)
    p.add_argument('--mode',choices=('smoke','full'),default='smoke')
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--lp-time',type=float,default=30)
    p.add_argument('--max-support',type=int,default=3000)
    p.add_argument('--plan',action='store_true')
    p.add_argument('--verify-only',action='store_true')
    p.add_argument('--selftest',action='store_true')
    a=p.parse_args()
    if a.selftest:return selftest()
    require(1<=a.workers<=8 and a.lp_time>0,'invalid workers/time')
    old=a.stage9d_out.resolve();out=(a.out or Path('outputs/stage9e_'+a.mode)).resolve()
    tasks=plan(old)
    if a.mode=='smoke':
        byid={task_id(t):t for t in tasks};tasks=[byid[i] for i in SMOKE_IDS]
    print(f'[PLAN] Stage {VERSION}, {a.mode}, {len(tasks)} witness cells, <= {4*len(tasks)} sparse LP proposals, 0 training epochs, workers={a.workers}, {a.lp_time}s/LP',flush=True)
    if a.plan:
        for t in tasks:print(task_id(t),t['lp_width_pp'])
        return
    # Validate exact inherited Stage 9D code and TNTP inputs before any proof.
    mf=read_json(old/'manifest.json');contract=mf['contract'];root=Path(__file__).resolve().parent
    for k,h in contract['code'].items():require(sha256(root/k)==h,'Stage 9D code mismatch '+k)
    for k,h in contract['inputs'].items():
        f=root/k if k=='stage9d_targets.json' else a.data_root/k
        require(sha256(f)==h,'Stage 9D input mismatch '+k)
    # Hash the actual frozen snapshots in addition to raw result targets.
    shots={n:sha256(old/'snapshots'/'ref'/n/'interior'/'snapshot.npz') for n in sorted({t['network'] for t in tasks})}
    m=dict(version=VERSION,mode=a.mode,source_manifest_sha256=sha256(old/'manifest.json'),
           code_sha256=sha256(__file__),tasks=tasks,snapshots=shots,lp_time=a.lp_time,max_support=a.max_support)
    mp=out/'manifest.json'
    if mp.exists():require(read_json(mp)==m,'Stage 9E contract differs; use another --out')
    else:
        require(not a.verify_only,'missing Stage 9E manifest')
        atomic_json(mp,m)
    start=time.monotonic();rows=[]
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs=[ex.submit(job,t,a.data_root.resolve(),old,out,a.lp_time,a.max_support,a.verify_only) for t in tasks]
        for f in as_completed(futs):rows.append(f.result())
    rows.sort(key=lambda x:x['id'])
    tag='verification' if a.verify_only else 'summary'
    if not a.verify_only:
        with (out/'summary.csv').open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    res=dict(version=VERSION,mode=a.mode,total=len(rows),certified_open=sum(r['status']=='certified_open' for r in rows),
             unresolved=sum(r['status']=='unresolved' for r in rows),exact_checks=len(rows),seconds=round(time.monotonic()-start,3),
             manifest_sha256=sha256(mp))
    atomic_json(out/(tag+'.json'),res);print('[COMPLETE]',json.dumps(res),flush=True)


def selftest():
    # Three diamonds; a and b lie in the first and third. Local turn metrics do
    # not determine their correlation. Exact nonnegative product perturbations
    # must demonstrate positive risk width without enumerating routes.
    edges=[(0,1),(0,2),(1,3),(2,3),(3,4),(3,5),(4,6),(5,6),(6,7),(6,8),(7,9),(8,9)]
    u=np.array([i for i,j in edges],dtype=np.int32);v=np.array([j for i,j in edges],dtype=np.int32)
    q=np.zeros((10,10),dtype=np.int64);q[0,9]=100*UNIT
    n=SimpleNamespace(n=10,z=10,m=12,nr=1,first=1,origins=np.array([0]),u=u,v=v,qoff=q.astype(float),costs=lambda x:np.ones(12))
    z=dict(q=q,x=np.full(12,50*UNIT,dtype=np.int64),oo=np.zeros(12,dtype=np.int32),ee=np.arange(12,dtype=np.int32),
           d=np.array([[0.,1.,1.,2.,3.,3.,4.,5.,5.,6.]]),w=np.full(12,50*UNIT,dtype=np.int64))
    for mode,ps,noise,a,b in [('anon_turn',(),False,0,10),('win32',[(2,4,6,8),(2,4,6,9),(3,4,6,8),(3,4,6,9)],False,0,10),
                              ('od_link',(),True,0,2),('anon_turn',(),True,0,2),('win32',[(2,4,6)],True,0,2)]:
        p=make_problem(n,z,a,b,mode,ps,noise);r=find_witness(p,25.,10)
        require(r['status']=='certified_open','selftest failed '+mode+str(noise))
        require(exact_check(p,r['positive_witness'])-exact_check(p,r['negative_witness'])==unrat(r['exact_lower_pp']),'selftest width')
        witness=r['positive_witness'] or r['negative_witness'];bad=witness+[witness[0]]
        try:exact_check(p,bad)
        except ValueError:pass
        else:raise AssertionError('duplicate witness accepted')
        print('[SELFTEST]',mode,'noise',noise,'exact lower',float(unrat(r['exact_lower_pp'])))
    print('PASS Stage 9E 5 synthetic witness cases + duplicate-key regression')


if __name__=='__main__':
    main()
