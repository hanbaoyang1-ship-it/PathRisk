"""Certificate-aware Stage10.3 experimental engine, run in Stage9D repository."""
from collections import defaultdict
from fractions import Fraction as F
from pathlib import Path
import hashlib
import json
import math
import time
import warnings

import numpy as np
from traffic_core import Network, require, atomic_json, atomic_npz
from precision import UNIT, PRICE, rat, unrat, audit
from risk_lp import observe_gap
from run_stage9d import load_world_cache_9d
import fixed_core as core
import lower
from primal_witness import verify_exact_rational_witness_od_link

M = core.MARKOV_M
THRESHOLD = F(1, 100000)
GAP_LIMIT = 1e-5


def read(p):
    return json.loads(Path(p).read_text(encoding="utf-8-sig"))


def digest(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda:f.read(1<<20), b""):
            h.update(b)
    return h.hexdigest()


def snapshot_folder(root, net, regime):
    return Path(root)/"snapshots"/regime/net/"interior"


def snapshot_fingerprint(folder):
    return {f:digest(folder/f) for f in ("snapshot.npz","ref_paths.json","meta.json")}


def exact_markov_window_values(n,z,patterns):
    """Independent exact rational count calculation, in integer flow units.
    Only needed for 32 frozen censor patterns; no floating-point threshold tests.
    """
    edge=[{} for _ in range(n.nr)]
    incoming=[defaultdict(int) for _ in range(n.nr)]
    for ko,eo,fo in zip(z["oo"],z["ee"],z["w"]):
        k,e,f=int(ko),int(eo),int(fo)
        if f:
            edge[k][e]=f
            incoming[k][int(n.v[e])]+=f
    out=[]
    for pat in patterns:
        value=F(0)
        for k in range(n.nr):
            if not all(e in edge[k] for e in pat):
                continue
            v=F(edge[k][pat[0]])
            for e1,e2 in zip(pat,pat[1:]):
                v*=F(edge[k][e2],incoming[k][int(n.v[e1])])
            value+=v
        out.append(value)
    return out


def censor_bounds(exact, lo, hi, k):
    """Original true-count release rule m>=k; closed OUTER relaxation for hidden m<k.
    Kept exact means are enclosed by the original rational sandwiches.
    An inner margin for lower witnesses is STRICT, even at the boundary.
    """
    require(len(exact)==len(lo)==len(hi) and isinstance(k,int) and k>=0,"censor input")
    cutoff=F(k*UNIT)
    left=[];right=[];released=[];margins={}
    for j,(value,l,h) in enumerate(zip(exact,lo,hi)):
        require(F(int(l),M)<=value<=F(int(h),M),"exact Markov count outside sandwich")
        keep=value>=cutoff
        released.append(keep)
        if keep:
            left.append(int(l));right.append(int(h))
        else:
            left.append(0);right.append(int(cutoff*M))
            # delta <= (cutoff-base)*(1-1e-6) ensures true count strictly < cutoff.
            # The path-flow nonnegativity check enforces the lower limit 0.
            margins[j]=(None,(cutoff-value)*F(999999,1000000))
    return left,right,released,margins


def classify(lo,hi):
    require(F(0)<=lo<=hi,"invalid certificate interval")
    if lo>THRESHOLD:
        return "certified_open"
    if hi<=THRESHOLD:
        return "certified_closed"
    return "unresolved"


def audited_gap(n,z):
    q=z["q"].astype(float)/UNIT
    x=z["x"].astype(float)/UNIT
    m=observe_gap(n,x,q=q)
    gap=float(m["relative_gap"])
    require(math.isfinite(gap) and gap>=-1e-10,"invalid global relative gap")
    # Independently use full network shortest paths rather than the frozen DAG.
    costs=n.costs(x)
    dist=n.shortest(costs)
    sp=sum(float(q[int(n.origins[k]),int(j)])*float(dist[int(k),int(j)]) for k,j in zip(n.oi,n.di))
    direct=(float(costs@x)-sp)/float(costs@x)
    require(abs(gap-direct)<=1e-10,"two gap computations disagree")
    require(float(m["balance_error"])<=1e-7+1e-12*float(q.sum()),"gap balance audit")
    return dict(relative_gap=gap,independent_shortest_gap=direct,**{k:float(v) for k,v in m.items() if k!="relative_gap"})


def get_world(data_root, snap_root, net, regime="ref"):
    W=load_world_cache_9d(data_root,snap_root,net,regime,"interior",audit_paths=True)
    n,z,g,_,_,_,_,Q,_,_,_,meta=W
    require(np.array_equal(z["q"],np.rint(n.qoff*UNIT).astype(np.int64)),"snapshot OD differs from TNTP")
    require(int(meta["full_dag_routes"])==int(g.counts["full"]) and int(meta["Q"])==Q,"snapshot metadata mismatch")
    return W


def prepared_world(data_root,out):
    """Only accept a reconstructed INTERIOR snapshot with independently rechecked gap <= 1e-5."""
    out=Path(out); folder=snapshot_folder(out,"Winnipeg","gap_1e5_fixed")
    receipt=out/"prep_winnipeg.json"
    if receipt.is_file():
        r=read(receipt)
        require(r["status"]=="gap_pass" and r["files"]==snapshot_fingerprint(folder),"invalid prep cache")
        W=get_world(data_root,out,"Winnipeg","gap_1e5_fixed")
        require(audited_gap(W[0],W[1])["relative_gap"]<=GAP_LIMIT,"cached gap failed")
        return r
    n=Network(data_root,"Winnipeg")
    attempts=[]
    for goal in (5e-6,2e-6,1e-6):
        start=time.monotonic()
        try:
            _,(z,rp,_,meta)=core.prepare_network_world_9d(
                data_root,"Winnipeg",mode="gap_1e5_fixed",target_gap=goal,
                max_bfw_iter=6000,per_lim=60.0,workers=1,require_true_interior=True)
            gap=audited_gap(n,z)
            ok=(gap["relative_gap"]<=GAP_LIMIT and gap["independent_shortest_gap"]<=GAP_LIMIT and
                meta["final_gap"]<=GAP_LIMIT and meta["interior_method"]!="vertex_fallback")
            attempts.append(dict(target=goal,status="accepted" if ok else "rejected",
                metadata_gap=meta["final_gap"],audit=gap,seconds=time.monotonic()-start,
                fit_mode=meta["fit_mode"],interior_method=meta["interior_method"]))
            print("[PREP GAP]",attempts[-1],flush=True)
            atomic_json(out/"prep_attempts.json",attempts)
            if not ok:
                continue
            atomic_npz(folder/"snapshot.npz",**z)
            atomic_json(folder/"ref_paths.json",[[int(k),list(p),int(f)] for k,p,f in rp])
            atomic_json(folder/"meta.json",dict(meta,stage10_3_gap_audit=gap,bfw_target=goal))
            # Read freshly written files with the normal loader before committing receipt.
            verified=get_world(data_root,out,"Winnipeg","gap_1e5_fixed")
            require(audited_gap(verified[0],verified[1])["relative_gap"]<=GAP_LIMIT,"post-save gap")
            result=dict(status="gap_pass",attempts=attempts,files=snapshot_fingerprint(folder))
            atomic_json(receipt,result)
            return result
        except Exception as e:
            attempts.append(dict(target=goal,status="error",error=repr(e),seconds=time.monotonic()-start))
            atomic_json(out/"prep_attempts.json",attempts)
            print("[PREP ERROR]",attempts[-1],flush=True)
    raise RuntimeError("No reconstructed interior snapshot met 1e-5. C blocked; no substituted reference world.")


def verify_upper(W,a,b,mode,patterns,lo,hi,rec,art):
    """Exact verification independent of the numerical LP matrix, same DP as Stage9D.
    All B/C/D calls are fixed-OD/fixed-link, zero noise.
    """
    n,z,g,c,sh,S,_,Q,weights,*_=W
    if art is None:
        require(rec["status"]!="optimal","missing optimal dual artifact")
        require(unrat(rec["cert_upper_pp"])==core.demand_cap_pp(weights,Q),"wrong fallback cap")
        return False
    require(rec["status"]=="optimal","unexpected artifact for failed solve")
    require(art["delta_x"]==art["delta_q"]==0 and art["ue_eps"] is None and int(art["delta_ue_int"])==0,"unexpected noise settings")
    x=[int(v)*M for v in z["x"]]
    if mode=="anon_turn":
        require(art["delta_t"]==0,"unexpected turn noise")
        tm=lambda key:{(int(e),int(f)):int(v) for e,f,v in art[key]}
        cert=core.certify_general_turn_dual(g,x,x,weights,weights,c,sh,0,Q,a,b,set(lo),lo,hi,
            art["lam_max_int"],tm("tau_max"),int(art["gamma_max_int"]),
            art["lam_min_int"],tm("tau_min"),int(art["gamma_min_int"]),int(art["scale"]),THRESHOLD)
    else:
        require(art["delta_w"]==0 and art["patterns"]==[list(p) for p in patterns],"wrong window artifact")
        cert=core.certify_general_window_dual(g,x,x,weights,weights,c,sh,0,Q,a,b,patterns,lo,hi,
            art["lam_max_int"],art["mu_max_int"],int(art["gamma_max_int"]),
            art["lam_min_int"],art["mu_min_int"],int(art["gamma_min_int"]),int(art["scale"]),THRESHOLD)
    require(unrat(cert["upper"])==unrat(rec["cert_upper_pp"]),"exact dual replay mismatch")
    require(float(unrat(cert["upper"]))+1e-5>=rec["lp_width_pp"],"LP width exceeds exact upper")
    return True


def interval(W,a,b,mode,patterns=(),sensor_lo=(),sensor_hi=(),censor_margins=None,lp_time=180.,witness_time=30.):
    """Use certified upper and, when needed, separately verified strict lower witnesses."""
    n,z,g,c,sh,S,_,Q,weights,rp,dsets,meta=W
    patterns=tuple(tuple(p) for p in patterns)
    if mode=="anon_turn":
        rec,art=core.solve_and_certify_general_turn(n,g,z["x"],weights,c,sh,S,Q,a,b,sensor_lo,sensor_hi,
            threshold=THRESHOLD,time_limit=lp_time)
    else:
        rec,art=core.solve_and_certify_general_window(n,g,z["x"],weights,c,sh,S,Q,a,b,patterns,sensor_lo,sensor_hi,
            threshold=THRESHOLD,time_limit=lp_time,explicit_window_bounds=True)
    verified=verify_upper(W,a,b,mode,patterns,sensor_lo,sensor_hi,rec,art)
    ub=unrat(rec["cert_upper_pp"])
    lb=F(0)
    witness=None
    if ub>THRESHOLD and rec["status"]=="optimal" and rec["lp_width_pp"]>float(THRESHOLD):
        prob=lower.make_problem(n,z,a,b,mode,patterns)
        if censor_margins is not None:
            require(mode=="win32","censor problem mode")
            for j,bnd in censor_margins.items():
                prob.bounds["win",j]=bnd
        witness=lower.find_witness(prob,rec["lp_width_pp"],lp_time=witness_time)
        positive=lower.exact_check(prob,witness["positive_witness"])
        negative=lower.exact_check(prob,witness["negative_witness"])
        require(positive>=0>=negative,"witness signs")
        lb=positive-negative
        require(lb==unrat(witness["exact_lower_pp"]),"rational witness replay mismatch")
        # Optional fixed-OD-only stronger witness if the product-flow search is inconclusive.
        if mode=="od_link" and lb<=THRESHOLD:
            r2,a2,p2,pa2=core.solve_od_lp_and_witness_v3(n,g,z["x"],rp,c,weights,Q,a,b,THRESHOLD,lp_time=lp_time)
            if p2["rational_ok"] and unrat(p2["exact_lower_pp"])>lb:
                verify_exact_rational_witness_od_link(n,rp,Q,a,b,pa2,p2["exact_lower_pp"],
                    dag_edge_sets=dsets,q_int=z["q"],x_int=z["x"])
                lb=unrat(p2["exact_lower_pp"])
                witness=dict(source="od_path_rational_fallback",proof=p2,artifact=pa2,product_attempt=witness)
    require(lb<=ub,"exact lower exceeds certified upper")
    return dict(classification=classify(lb,ub),exact_lower_pp=rat(lb),cert_upper_pp=rat(ub),
        lower_pp=float(lb),upper_pp=float(ub),upper_dp_replayed=verified,
        numerical=rec,upper_artifact=art,lower_witness=witness,
        lp_width_pp=rec.get("lp_width_pp"),lp_status=rec["status"])


def censor_task(W,t):
    n,z,g,*_=W
    a,b=t["a"],t["b"]; pats=[tuple(p) for p in t["patterns"]]
    _,_,lo,hi=core.exact_markov_turns_and_windows(n,z["q"],z["oo"],z["ee"],z["w"],pats)
    actual=exact_markov_window_values(n,z,pats)
    l,h,mask,margin=censor_bounds(actual,lo,hi,t["k"])
    # Check original Stage9D mask exactly; don't silently change protocol.
    oldmask=[i>=t["k"]*UNIT*M for i in lo]
    require(mask==oldmask,"exact threshold mask differs from old floor rule")
    require(sum(mask)==t["old_by_k"][str(t["k"])]["kept"],"original release mask count mismatch")
    return pats,l,h,mask,margin,actual
