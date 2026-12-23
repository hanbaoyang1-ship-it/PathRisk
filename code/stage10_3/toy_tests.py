"""Exact symmetric merge/split counterexample, explicit LP oracle, regression tests."""
from contextlib import contextmanager
from pathlib import Path
from fractions import Fraction as F
from types import SimpleNamespace
from unittest.mock import patch
import tempfile
import warnings
import numpy as np
from scipy.optimize import linprog
from traffic_core import Network, require
from risk_lp import dag_arcs
from precision import UNIT, audit, full_graph, rat, unrat
from od_certificate import od_weights
import fixed_core as core
from engine import M,THRESHOLD,audited_gap,interval,censor_bounds,exact_markov_window_values

A_NAMES=("exact_counterexample","od_link","anon_turn","all_windows_1_to_5")
E_NAMES=("fixed_q_cap","variable_q_cap","fractional_cap","invalid_cap_input",
         "window_exact_dual_gt100","turn_exact_dual_gt100","window_timeout_cap",
         "turn_timeout_cap","explicit_interval_and_censor","variable_od_real_lp")
def path_windows(p,lengths):
    return [p[i:i+h] for h in lengths for i in range(len(p)-h+1)]

@contextmanager
def fixture(kind):
    """Real TNTP parser, isolated toy network, not a real SiouxFalls data directory."""
    if kind=="merge":
        edges=[(0,2),(2,4),(0,3),(3,4),(4,5),(5,6),(6,7),(7,8),(8,9),
               (9,10),(10,1),(9,11),(11,1)]
        P=[(i,i+1,4,5,6,7,8,j,j+1) for i in (0,2) for j in (9,11)]
        flows=[F(25)]*4
        a,b=0,9
    elif kind=="chain":
        edges=[(0,2),(2,3),(3,4),(4,1)]
        P=[tuple(range(4))];flows=[F(100)];a,b=0,3
    else:
        raise ValueError(kind)
    with tempfile.TemporaryDirectory(prefix="pathrisk103_toy_") as tmp:
        d=Path(tmp)/"SiouxFalls";d.mkdir()
        N=max(max(e) for e in edges)+1
        net=f"<NUMBER OF ZONES> 2\n<NUMBER OF NODES> {N}\n<FIRST THRU NODE> 1\n<NUMBER OF LINKS> {len(edges)}\n<END OF METADATA>\n"
        net+="".join(f"{u+1} {v+1} 100 1 1 0.15 4 1 0 1 ;\n" for u,v in edges)
        (d/"toy_net.tntp").write_text(net,encoding="utf8")
        (d/"toy_trips.tntp").write_text("<NUMBER OF ZONES> 2\n<TOTAL OD FLOW> 100\n<END OF METADATA>\nOrigin 1\n2 : 100;\n",encoding="utf8")
        n=Network(tmp,"SiouxFalls")
        x_int=np.array([int(sum(f*UNIT for p,f in zip(P,flows) if e in p)) for e in range(n.m)],dtype=np.int64)
        q=np.rint(n.qoff*UNIT).astype(np.int64)
        oo,ee,dist=dag_arcs(n,x_int/UNIT,n.costs(x_int/UNIT))
        w=x_int[ee].copy()
        require(np.array_equal(audit(n,q,oo,ee,dist,w),x_int),"toy integer snapshot")
        z=dict(q=q,x=x_int,oo=oo,ee=ee,d=dist,w=w)
        g=full_graph(n,q,oo,ee,dist,x_int)
        c,sh,S,cbar=core.dimensionless_price_info(n,g,q,x_int)
        Q=int(q.sum())
        rp=[(0,p,int(f*UNIT)) for p,f in zip(P,flows)]
        W=(n,z,g,c,sh,S,cbar,Q,od_weights(n,q),rp,[set(range(n.m))],dict(full_dag_routes=len(P)))
        require(g.counts["full"]==len(P),"unexpected extra paths")
        # Independently enumerate via physical adjacency (not the implementation's product state).
        adj={u:[] for u in range(n.n)}
        for e,(u,v) in enumerate(edges):adj[u].append((e,v))
        found=[]
        def dfs(u,p):
            if u==1:found.append(p);return
            for e,v in adj[u]:dfs(v,p+(e,))
        dfs(0,())
        require(sorted(found)==sorted(P),"physical path enumeration mismatch")
        yield W,P,flows,a,b


def observables(P,flows,obs):
    return [sum(f for p,f in zip(P,flows) if obsrow in path_windows(p,(len(obsrow),))) for obsrow in obs]


def close(actual,expected,tol=1e-7):
    require(abs(float(actual)-float(expected))<=tol,f"expected {expected}, got {actual}")


def analytic(W,P,a,b):
    n,z,*_=W
    f1=[F(50),F(0),F(0),F(50)]
    f2=[F(0),F(50),F(50),F(0)]
    patterns=sorted({p0 for p in P for p0 in path_windows(p,range(1,6))})
    require(sum(f1)==sum(f2)==100 and min(f1+f2)>=0,"invalid analytic path flows")
    require(observables(P,f1,patterns)==observables(P,f2,patterns),"local observations differ")
    x=observables(P,f1,[(e,) for e in range(n.m)])
    require(x==[F(int(v),UNIT) for v in z["x"]],"analytic integer link mismatch")
    # Exact BPR (rational parameters): each path has two 50-flow edges at each end
    # and five 100-flow corridor edges. All four possible routes have identical cost.
    cost=[1+F(3,20)*(v/100)**4 for v in x]
    pathcost=[sum(cost[e] for e in p) for p in P]
    require(len(set(pathcost))==1,"analytic UE cost mismatch")
    r=lambda f:sum(v for p,v in zip(P,f) if a in p and b in p)
    require(r(f1)==50 and r(f2)==0,"analytic risk")
    gap=audited_gap(n,z);close(gap["relative_gap"],0,1e-12)
    return dict(status="pass",width_pp=50,all_paths=[list(p) for p in P],a=a,b=b,
                world1_trips=[rat(v) for v in f1],world2_trips=[rat(v) for v in f2],
                all_windows_1_to_5=len(patterns),path_costs=[rat(v) for v in pathcost],
                exact_wardrop=True,full_network_gap=gap)


def A(index):
    with fixture("merge") as (W,P,flows,a,b):
        proof=analytic(W,P,a,b)
        if index==0:
            return proof
        n,z,*_=W
        mode=A_NAMES[index]
        # Explicit LP uses nested observations and literal contiguous slice match.
        lengths=(1,) if index==1 else (1,2) if index==2 else tuple(range(1,6))
        pats=sorted({t for p in P for t in path_windows(p,lengths)})
        mat=np.array([[1]*len(P)]+[[int(t in path_windows(p,(len(t),))) for p in P] for t in pats],float)
        rhs=mat@np.array(flows,float)
        obj=np.array([int(a in p and b in p) for p in P],float)
        # HiGHS scheduler may be process-global: never initialize it with
        # the automatic default before a threads=1 implicit/witness LP.
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore",message="Unrecognized options detected.*threads")
            r1=linprog(obj,A_eq=mat,b_eq=rhs,bounds=(0,None),method="highs",options={"threads":1})
            r2=linprog(-obj,A_eq=mat,b_eq=rhs,bounds=(0,None),method="highs",options={"threads":1})
        require(r1.success and r2.success,f"toy explicit LP failure: min={r1.status} {r1.message}; max={r2.status} {r2.message}")
        close(r1.fun,0);close(-r2.fun,50)
        if index==1:
            rec=interval(W,a,b,"od_link",lp_time=10,witness_time=10)
        elif index==2:
            tl,th,_,_=core.exact_markov_turns_and_windows(n,z["q"],z["oo"],z["ee"],z["w"],[])
            rec=interval(W,a,b,"anon_turn",sensor_lo=tl,sensor_hi=th,lp_time=10,witness_time=10)
        else:
            # Length 1 and 2 included in explicit oracle. On this toy all turn counts
            # are forced by link incidence; no joint turn/window implementation assumed.
            wp=[t for t in pats if len(t)>=3]
            require(all(not(a in t and b in t) for t in wp),"toy alias")
            _,_,lo,hi=core.exact_markov_turns_and_windows(n,z["q"],z["oo"],z["ee"],z["w"],wp)
            rec=interval(W,a,b,"win32",wp,lo,hi,lp_time=10,witness_time=10)
        require(rec["lp_status"]=="optimal",f"toy implicit LP failure: {rec['numerical'].get('lp_diagnostics',rec['numerical'])}")
        close(rec["numerical"]["lp_lo_pp"],0);close(rec["numerical"]["lp_hi_pp"],50)
        close(rec["upper_pp"],50)
        # Exact analytic lower of 50 is stronger than heuristic product witness.
        require(unrat(rec["cert_upper_pp"])>=50,"upper contradicts exact analytic witness")
        return dict(status="pass",classification="certified_open",observation=mode,
                    exact_lower_pp=rat(F(50)),cert_upper_pp=rec["cert_upper_pp"],lower_pp=50.,upper_pp=rec["upper_pp"],
                    explicit_lo_pp=float(r1.fun),explicit_hi_pp=float(-r2.fun),
                    analytical_proof=proof,pathrisk=rec)


def E(index):
    fn=core.demand_cap_pp
    if index==0:
        require(fn({(0,1):10},10)==100,"fixed cap")
        return dict(status="pass",cap_pp=100)
    if index==1:
        require(fn({(0,1):11},10)==110,"variable cap")
        return dict(status="pass",cap_pp=110)
    if index==2:
        r=fn({(0,1):2,(1,2):2},3)
        require(r==F(400,3),"fractional cap")
        return dict(status="pass",cap=rat(r))
    if index==3:
        for q,Q in [({(0,1):-1},1),({(0,1):1},0),({(0,1):1.5},1),({(0,1):1},1.5)]:
            try:
                fn(q,Q)
            except (ValueError,TypeError):
                continue
            raise ValueError("invalid OD upper or Q accepted")
        return dict(status="pass")
    with fixture("chain") as (W,P,flows,a,b):
        n,z,g,c,sh,S,_,Q,w,*_=W
        zeros=[0]*n.m
        xhi=[2*int(v)*M for v in z["x"]]
        qlo={k:0 for k in w};qhi={k:2*v for k,v in w.items()}
        tl,th,_,_=core.exact_markov_turns_and_windows(n,z["q"],z["oo"],z["ee"],z["w"],[])
        opts=dict(delta_x=1.,delta_q=1.,threshold=THRESHOLD,time_limit=10.)
        if index==4:
            d=core.certify_general_window_dual(g,zeros,xhi,qlo,qhi,c,sh,0,Q,a,b,[],[],[],
                zeros,[],0,zeros,[],0,1,THRESHOLD)
            require(unrat(d["upper"])==200,"window cert clipped at 100")
            return dict(status="pass",cert=d)
        if index==5:
            d=core.certify_general_turn_dual(g,zeros,xhi,qlo,qhi,c,sh,0,Q,a,b,set(tl),
                {k:0 for k in tl},{k:2*v for k,v in th.items()},zeros,{},0,zeros,{},0,1,THRESHOLD)
            require(unrat(d["upper"])==200,"turn cert clipped at 100")
            return dict(status="pass",cert=d)
        if index in (6,7):
            with patch.object(core,"linprog",return_value=SimpleNamespace(success=False)):
                if index==6:
                    r,art=core.solve_and_certify_general_window(n,g,z["x"],w,c,sh,S,Q,a,b,[],[],[],**opts)
                else:
                    r,art=core.solve_and_certify_general_turn(n,g,z["x"],w,c,sh,S,Q,a,b,tl,th,delta_t=1.,**opts)
            require(art is None and r["status"]!="optimal" and unrat(r["cert_upper_pp"])==200,"unsafe timeout cap")
            return dict(status="pass",fallback=r)
        if index==8:
            wp=[(0,1,2)]
            ex=exact_markov_window_values(n,z,wp)
            require(ex==[Q],"exact count")
            l,h,mask,margin=censor_bounds(ex,[Q*M],[Q*M],150)
            require(l==[0] and h==[150*UNIT*M] and mask==[False] and 0<margin[0][1]<50*UNIT,"strict inner censor bound")
            # Need actual inequality rows, not the (0+150)/2 midpoint; full allowed interval [0,150].
            r,art=core.solve_and_certify_general_window(n,g,z["x"],w,c,sh,S,Q,a,b,wp,l,h,
                explicit_window_bounds=True,**opts)
            require(r["status"]=="optimal",f"censor interval LP: {r.get('lp_diagnostics',r)}")
            close(r["lp_lo_pp"],0);close(r["lp_hi_pp"],150);close(unrat(r["cert_upper_pp"]),150)
            # Edge case exact equality at threshold: release, never treated as suppressed.
            _,_,mask2,m2=censor_bounds(ex,[Q*M],[Q*M],100)
            require(mask2==[True] and not m2,"threshold equality")
            # Exercise the real censor-aware rational lower-witness pipeline on
            # a separate merge/split case, where some exact windows are hidden.
            with fixture("merge") as (V,VP,Vf,va,vb):
                vn,vz,*_=V
                vp=sorted({t for p in VP for t in path_windows(p,(3,4,5))})
                _,_,vlo,vhi=core.exact_markov_turns_and_windows(vn,vz["q"],vz["oo"],vz["ee"],vz["w"],vp)
                vx=exact_markov_window_values(vn,vz,vp)
                vl,vh,vm,margin2=censor_bounds(vx,vlo,vhi,75)
                require(any(vm) and not all(vm),"mixed release test")
                cert=interval(V,va,vb,"win32",vp,vl,vh,margin2,lp_time=10,witness_time=10)
                require(cert["classification"]=="certified_open" and unrat(cert["exact_lower_pp"])>THRESHOLD,
                        "strict censor lower proof missing")
                close(cert["lp_width_pp"],50)
            return dict(status="pass",result=r,strict_censor_witness_test=cert)
        if index==9:
            r1,_=core.solve_and_certify_general_window(n,g,z["x"],w,c,sh,S,Q,a,b,[],[],[],**opts)
            r2,_=core.solve_and_certify_general_turn(n,g,z["x"],w,c,sh,S,Q,a,b,tl,th,delta_t=1.,**opts)
            for r in (r1,r2):
                require(r["status"]=="optimal",f"variable demand LP: {r.get('lp_diagnostics',r)}")
                close(r["lp_lo_pp"],0);close(r["lp_hi_pp"],200);require(unrat(r["cert_upper_pp"])==200,"bad cap")
            return dict(status="pass",window=r1,turn=r2)
    raise ValueError(index)
