"""Cycle-permitting product-state OUTER LP and actual simple-path INNER witnesses.
Never infer nonidentifiability from the outer LP optimum. Exact dual correction
bounds all columns using total link mass and total exits; truncated enumeration
is used ONLY as an inner pool.
"""
from fractions import Fraction as F
from collections import defaultdict
import math,warnings,time
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csc_matrix
from precision import rat
from traffic_core import require
from primal_witness import sparse_rationalize_null,verify_exact_rational_witness_od_link
from geometry import allowed,adjacency

THRESH=F(1,100000)
SCALE=10**12

def build(rows,b,columns,risk,kinds):
    rr=[];cc=[];vv=[]
    for j,col in enumerate(columns):
        for i,v in col:rr.append(i);cc.append(j);vv.append(v)
    mat=csc_matrix((vv,(rr,cc)),shape=(len(rows),len(columns)),dtype=float)
    return dict(rows=rows,b=b,columns=columns,risk=risk,kinds=kinds,A=mat)

def outer(n,z,a,b):
    q,x=z['q'],z['x'];rows=[];rhs=[];row={};cols=[];risk=[];kinds=[]
    def rid(key,v=0):
        if key not in row:
            row[key]=len(rows);rows.append(key);rhs.append(int(v))
        else:require(rhs[row[key]]==int(v),'row RHS mismatch')
        return row[key]
    def state(k,o,u,mask):
        return rid(('state',k,u,mask),int(sum(map(int,q[o]))) if u==o and mask==0 else 0)
    for e in np.flatnonzero(x>0):rid(('link',int(e)),int(x[e]))
    for k,o0 in enumerate(n.origins):
        o=int(o0)
        for d in np.flatnonzero(q[o]>0):rid(('od',k,int(d)),int(q[o,d]))
        for u in range(n.n):
            for bm in range(4):state(k,o,u,bm)
        for e in allowed(n,o,x):
            u,v=int(n.u[e]),int(n.v[e])
            bit=(1 if e==a else 0)|(2 if e==b else 0)
            for bm in range(4):
                cols.append([(state(k,o,u,bm),1),(state(k,o,v,bm|bit),-1),(row['link',e],1)])
                risk.append(0);kinds.append('arc')
        for d0 in np.flatnonzero(q[o]>0):
            d=int(d0)
            for bm in range(4):
                cols.append([(state(k,o,d,bm),1),(row['od',k,d],1)])
                risk.append(int(bm==3));kinds.append('exit')
    return build(rows,rhs,cols,risk,kinds)

def solve_lp(problem,Q,seconds,bounds=(0,None),b_eq=None,sign=1):
    rhs=np.array(problem['b'],float)*1e6/Q if b_eq is None else b_eq
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',message='Unrecognized options detected.*threads')
        r=linprog(-sign*np.array(problem['risk'],float),A_eq=problem['A'],b_eq=rhs,bounds=bounds,
                 method='highs',options={'threads':1,'time_limit':seconds,'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
    return r

def exact_side(problem,Q,mass,sign,y,scale=SCALE):
    """Any integer row multipliers give an upper bound after per-kind residual
    correction. Independent exact sparse column checks; never trust LP dual feasibility.
    All actual nonnegative arc column flows sum to sum(x), exit/path flows to Q.
    """
    require(len(y)==len(problem['b']) and all(type(v)==int for v in y) and scale>0,"dual format")
    rem={k:0 for k in mass}
    for col,r,k in zip(problem['columns'],problem['risk'],problem['kinds']):
        v=sign*r*scale-sum(y[i]*coef for i,coef in col)
        rem[k]=max(rem[k],v)
    raw=sum(y_i*b for y_i,b in zip(y,problem['b']))+sum(rem[k]*int(mass[k]) for k in mass)
    return F(100*raw,Q*scale),rem

def upper_pair(problem,Q,mass,seconds):
    results=[];art=[]
    for sign in (1,-1):
        r=solve_lp(problem,Q,seconds,sign=sign)
        entry=dict(sign=sign,success=bool(r.success),status=int(r.status),message=str(r.message))
        if not r.success:
            results.append(entry);return F(100),results,None
        y=[int(round(-float(v)*SCALE)) for v in r.eqlin.marginals]
        cert,resid=exact_side(problem,Q,mass,sign,y)
        num=-float(r.fun)*100/1e6
        require(float(cert)+1e-6>=num,"exact dual bound < numerical value")
        entry.update(lp_signed_endpoint_pp=num,exact_side=rat(cert),residual=resid)
        results.append(entry);art.append(dict(sign=sign,y=y,scale=SCALE))
    upper=sum((F(*map(int,r['exact_side'])) for r in results),F(0))
    require(upper>=0,"negative width bound")
    return min(F(100),upper),results,art

def simple_pool(n,z,rp,per_origin=1500,expansion_cap=50000):
    """Bounded full DFS prefix, separate cap per origin. Only completeness permits
    using pool dual as a full-path upper. Continue through destinations if legally
    allowed because some paths terminate at another destination downstream.
    """
    x=z['x'];q=z['q'];pool={(int(k),tuple(p)) for k,p,_ in rp}
    details=[];complete=True
    for k,o0 in enumerate(n.origins):
        o=int(o0);adj=adjacency(n,allowed(n,o,x));terms=set(map(int,np.flatnonzero(q[o]>0)))
        # deterministic DFS; cap before adding another visit, never pretend exhaustive.
        stack=[(o,(),1<<o)];emitted=0;steps=0
        while stack and emitted<per_origin and steps<expansion_cap:
            u,p,vis=stack.pop();steps+=1
            if u in terms:
                pool.add((k,p));emitted+=1
            for v,e in reversed(adj[u]):
                if not (vis>>v)&1:stack.append((v,p+(e,),vis|(1<<v)))
        done=not stack;complete &= done
        details.append(dict(origin=o,paths_enumerated=emitted,expanded=steps,complete=done))
    return sorted(pool),complete,details

def path_problem(n,z,pool,a,b):
    q,x=z['q'],z['x'];rows=[];rhs=[];index={}
    for e in np.flatnonzero(x>0):
        index['link',int(e)]=len(rows);rows.append(('link',int(e)));rhs.append(int(x[e]))
    for k,o0 in enumerate(n.origins):
        for d in np.flatnonzero(q[int(o0)]>0):
            index['od',k,int(d)]=len(rows);rows.append(('od',k,int(d)));rhs.append(int(q[int(o0),d]))
    cols=[];risk=[]
    legal=[set(allowed(n,int(o),x)) for o in n.origins]
    for k,p in pool:
        require(p and all(e in legal[k] for e in p),"illegal path pool edge")
        o=int(n.origins[k]);nodes=[o]
        for e in p:
            require(int(n.u[e])==nodes[-1],"disconnected path pool")
            nodes.append(int(n.v[e]))
        require(len(set(nodes))==len(nodes),"non-simple path pool")
        require(q[o,nodes[-1]]>0,"invalid target OD")
        cols.append([(index['od',k,nodes[-1]],1)]+[(index['link',e],1) for e in p])
        risk.append(int(a in p and b in p))
    return build(rows,rhs,cols,risk,['path']*len(pool))

def lower_paths(n,z,rp,Q,a,b,pool,problem,seconds,max_support=3000):
    """Recover exact signed path perturbation from numerical proposal. No
    positive lower bound without independent original-path exact check."""
    ref={(int(k),tuple(p)):int(f) for k,p,f in rp}
    base=[ref.get(p,0) for p in pool]
    # reference feasibility independently guaranteed, audit matrix as well
    exact=[0]*len(problem['b'])
    for c,val in zip(problem['columns'],base):
        for i,v in c:exact[i]+=v*val
    require(exact==problem['b'],"path pool reference not feasible")
    lb=[];arts=[];diag=[]
    for sign in (1,-1):
        r=solve_lp(problem,Q,seconds,sign=sign)
        d=dict(sign=sign,success=bool(r.success),status=int(r.status),message=str(r.message))
        if r.success:
            perturb=r.x-np.asarray(base,float)*1e6/Q
            vals,gain,ok=sparse_rationalize_null(problem['A'],perturb,base,np.asarray(problem['risk'],float),Q,max_nc=max_support)
            d.update(support=int(np.count_nonzero(abs(perturb)>1e-9)),rationalized=bool(ok))
            if ok and vals and sign*gain>0:
                lb.append(gain);arts.append([[int(pool[j][0]),list(pool[j][1]),rat(v)] for j,v in sorted(vals.items())]);diag.append(d);continue
        lb.append(F(0));arts.append([]);diag.append(d)
    width=F(100,Q)*(lb[0]-lb[1])
    art=dict(max_witness=arts[0],min_witness=arts[1])
    verify_exact_rational_witness_od_link(n,rp,Q,a,b,art,rat(width),
        dag_edge_sets=[set(allowed(n,int(o),z['x'])) for o in n.origins],q_int=z['q'],x_int=z['x'])
    return width,art,diag

def expanded_audit(W,a,b,seconds,per_origin,expansion_cap):
    n,z,g,_,_,_,_,Q,_,rp,_,_=W
    P=outer(n,z,a,b)
    U,sides,dual=upper_pair(P,Q,dict(arc=sum(map(int,z['x'])),exit=Q),seconds)
    # Width upper proof replay, independent integer arithmetic.
    if dual:
        check=sum((exact_side(P,Q,dict(arc=sum(map(int,z['x'])),exit=Q),t['sign'],t['y'],t['scale'])[0] for t in dual),F(0))
        require(min(F(100),check)==U,"outer replay mismatch")
    out=dict(outer_upper=rat(U),outer_lp=sides,outer_dual=dual,outer_rows=len(P['rows']),outer_cols=len(P['columns']),
             outer_relaxation="all legal positive-link walks plus possible circulations; contains every simple path")
    L=F(0)
    if U>THRESH:
        pool,complete,details=simple_pool(n,z,rp,per_origin,expansion_cap)
        P2=path_problem(n,z,pool,a,b)
        L,proof,diag=lower_paths(n,z,rp,Q,a,b,pool,P2,seconds)
        out.update(pool_paths=len(pool),enumeration_complete=complete,enumeration=details,path_lower_witness=proof,path_lower_attempts=diag)
        if complete:
            Up,sides2,dual2=upper_pair(P2,Q,dict(path=Q),seconds)
            U=min(U,Up);out.update(complete_path_upper=rat(Up),complete_path_dual=dual2,complete_path_lp=sides2)
        # If incomplete, never interpret the pool optimum as an upper bound.
    require(F(0)<=L<=U,"exact lower > upper")
    out.update(status="certified_open_full_simple" if L>THRESH else "certified_closed_full_simple" if U<=THRESH else "unresolved_full_simple",
               exact_lower_pp=rat(L),cert_upper_pp=rat(U),lower_pp=float(L),upper_pp=float(U))
    return out
