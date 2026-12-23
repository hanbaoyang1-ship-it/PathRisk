"""Exact BPR travel-cost sandwiches and full-network support/gap audit.
Costs treat Network's loaded finite IEEE parameters as exact rationals.
Integer powers are exact; noninteger powers use correctly rounded Decimal
log/exp with outward endpoints. No float shortest path or gap clipping.
"""
from collections import defaultdict,deque
from fractions import Fraction as F
from heapq import heappop,heappush
import math
from decimal import Decimal, Context, ROUND_FLOOR, ROUND_CEILING, localcontext
import numpy as np
from precision import UNIT,rat
from traffic_core import require

COST_SCALE=10**12
GAP_LIMIT=F(1,10000)

def frac(v):
    return F(*map(int,v))

def allowed(n,o,positive=None):
    return [e for e in range(n.m) if (positive is None or positive[e]>0)
            and (int(n.u[e])>=n.first-1 or int(n.u[e])==o)
            and int(n.v[e])!=o]

def adjacency(n,es):
    adj=[[] for _ in range(n.n)]
    for e in es:adj[int(n.u[e])].append((int(n.v[e]),e))
    return adj

def dijkstra(adj,o,c):
    D=[None]*len(adj);D[o]=0;hp=[(0,o)]
    while hp:
        d,u=heappop(hp)
        if D[u]!=d:continue
        for v,e in adj[u]:
            v2=d+c[e]
            if D[v] is None or v2<D[v]:
                D[v]=v2;heappush(hp,(v2,v))
    return D

def reach(adj,src):
    seen=set(src);q=deque(src)
    while q:
        u=q.popleft()
        for v in adj[u]:
            if v not in seen:seen.add(v);q.append(v)
    return seen

def decimal_endpoint(r,rounding):
    with localcontext(Context(prec=60,rounding=rounding)):
        return Decimal(r.numerator)/Decimal(r.denominator)

def power_bounds(base,p):
    """Enclose base**p for positive rational base, exact binary exponent.
    Decimal ln and exp are correctly rounded to nearest (half even); one
    adjacent representable value on either side encloses each exact result.
    Rational multiplication of log endpoints avoids any sign-rounding issue.
    """
    require(base>=0 and p>0,"invalid noninteger power")
    if base==0:return F(0),F(0)
    if base==1:return F(1),F(1)
    a=decimal_endpoint(base,ROUND_FLOOR);b=decimal_endpoint(base,ROUND_CEILING)
    with localcontext(Context(prec=60)) as ctx:
        loglo=F(a.ln().next_minus(ctx));loghi=F(b.ln().next_plus(ctx))
    u=decimal_endpoint(loglo*p,ROUND_FLOOR);v=decimal_endpoint(loghi*p,ROUND_CEILING)
    with localcontext(Context(prec=60)) as ctx:
        lower=F(u.exp().next_minus(ctx));upper=F(v.exp().next_plus(ctx))
    require(0<=lower<=upper,"noninteger power interval failure")
    return lower,upper

def cost_bounds(n,x):
    """x is exact flow in UNIT-quantized flow units, not physical trips."""
    require(len(x)==n.m and all(v>=0 for v in x),"negative or wrong link flows")
    lo=[];hi=[]
    for e,flow in enumerate(x):
        p=float(n.p[e]); require(math.isfinite(p),"nonfinite BPR exponent")
        if not 0<p<=32:
            return None
        fixed,t0,b,cap=(F(float(v[e])) for v in (n.fixed,n.t0,n.b,n.cap))
        require(fixed>0 and t0>0 and b>=0 and cap>0,"invalid BPR")
        base=F(flow,UNIT)/cap
        if p==int(p):
            pl=ph=base**int(p)
        elif b==0:
            pl=ph=F(0)
        else:
            pl,ph=power_bounds(base,F(p))
        low=math.floor((fixed+t0*b*pl)*COST_SCALE)
        high=math.ceil((fixed+t0*b*ph)*COST_SCALE)
        require(low>0 and low<=high,"cost scale too coarse / invalid")
        lo.append(low);hi.append(high)
    return lo,hi

def check_balance(n,q,x):
    require(len(x)==n.m and all(v>=0 for v in x),"invalid aggregate flow")
    balance=[F(0)]*n.n;want=[0]*n.n
    for e,v in enumerate(x):
        balance[int(n.u[e])]+=v;balance[int(n.v[e])]-=v
    for o,d in zip(*np.nonzero(q)):
        v=int(q[o,d]);want[int(o)]+=v;want[int(d)]-=v
    require(balance==want,"exact global flow balance mismatch")

def global_gap(n,q,x,limit=GAP_LIMIT,cb=None):
    """Exact bound on (TSTT-SPTT)/TSTT for these q,x and full legal graph.
    TSTT is rounded outward per edge at integer cost*quantized-flow scale.
    Positive costs imply optimal simple paths; return to origin not needed.
    """
    check_balance(n,q,x)
    cb=cost_bounds(n,x) if cb is None else cb
    if cb is None:return dict(status="unsupported_BPR_exponent",gap_lower=None,gap_upper=None)
    lo,hi=cb
    tl=sum(math.floor(F(v)*c) for v,c in zip(x,lo))
    th=sum(math.ceil(F(v)*c) for v,c in zip(x,hi))
    require(0<tl<=th,"invalid TSTT")
    sl=sh=0
    for o0 in n.origins:
        o=int(o0);adj=adjacency(n,allowed(n,o))
        dl=dijkstra(adj,o,lo);dh=dijkstra(adj,o,hi)
        for d in np.flatnonzero(q[o]>0):
            d=int(d);m=int(q[o,d])
            require(dl[d] is not None and dh[d] is not None,"unreachable OD")
            sl+=m*dl[d];sh+=m*dh[d]
    low=max(F(0),1-F(sh,tl));high=1-F(sl,th)
    require(0<=low<=high,"inconsistent gap bounds (are exact path flows feasible?)")
    status="certified_pass" if high<=limit else "certified_fail" if low>limit else "unresolved_boundary"
    return dict(status=status,gap_lower=rat(low),gap_upper=rat(high),lower=float(low),upper=float(high),
                cost_scale=COST_SCALE,limit=rat(limit),tstt_lo=str(tl),tstt_hi=str(th),sptt_lo=str(sl),sptt_hi=str(sh))

def shortest_support(W):
    n,z,g,*_=W;q=z["q"];x=list(map(int,z["x"]))
    check_balance(n,q,x)
    cb=cost_bounds(n,x)
    if cb is None:return dict(status="unresolved_BPR_exponent",coverage=None)
    lo,hi=cb
    rows=[];missing=[];unreachable=0;total_possible=0
    for k,o,terms,order,adj0,_ in g.groups["full"]:
        k=int(k);o=int(o)
        all_es=allowed(n,o);adj=adjacency(n,all_es)
        dl=dijkstra(adj,o,lo);dh=dijkstra(adj,o,hi)
        possible=[]
        for e in all_es:
            u,v=int(n.u[e]),int(n.v[e])
            # Every shortest route prefix is shortest in this origin's legal graph.
            # Exact equality can only hold when the outward interval overlaps.
            if x[e]>0 and dl[u] is not None and dl[v] is not None and dh[u] is not None and dh[v] is not None and dl[u]+lo[e]<=dh[v] and dh[u]+hi[e]>=dl[v]:
                possible.append(e)
        cand=[[] for _ in range(n.n)];rev=[[] for _ in range(n.n)]
        for e in possible:
            u,v=int(n.u[e]),int(n.v[e]);cand[u].append(v);rev[v].append(u)
        from_o=reach(cand,[o]);to_d=reach(rev,terms)
        possible_use={e for e in possible if int(n.u[e]) in from_o and int(n.v[e]) in to_d}
        old={e for lst in adj0.values() for e,_ in lst}
        omit=sorted(possible_use-old);total_possible+=len(possible_use)
        unreachable+=len(set(terms)-from_o)
        if omit:missing.extend([[k,e] for e in omit])
        rows.append(dict(origin=o,possible_shortest_arcs=len(possible_use),missing_possible=len(omit),od_without_possible_positive_shortest=len(set(terms)-from_o)))
    return dict(status="complete_possible_shortest_support" if not missing else "unresolved_possible_missing_shortest_arcs",
        coverage=not missing,possible_shortest_arcs=total_possible,missing_possible=missing,
        od_without_possible_positive_shortest=unreachable,origins=rows,
        reference_gap=global_gap(n,q,x,limit=F(1,1000000),cb=cb),
        scope="all shortest paths in nominal full graph using positive observed links; not all near-equilibrium/simple paths")
