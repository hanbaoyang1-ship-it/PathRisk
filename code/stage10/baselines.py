"""Stage10 independent path-enumeration, column-generation and MEUE solvers.
Only the frozen graph and sensor values are shared with Stage9D.
All flow LPs scale total OD to 10000, so objective / 100 is percentage points.
"""
from array import array
from collections import defaultdict
import math
import time
import warnings
import numpy as np
from scipy.optimize import linprog, minimize, OptimizeWarning
from scipy.sparse import csc_matrix, eye, hstack

SCALE = 10000.0
PRIMAL_TOL = 2e-7  # scaled flow units, 2e-9 pp
RC_TOL = 1e-8
GAP_TOL_PP = 1e-6

class Budget(Exception):
    pass

def check_time(deadline):
    if time.monotonic() >= deadline:
        raise Budget("time_budget")

def lp(c, A, rhs, deadline):
    check_time(deadline)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", OptimizeWarning)
        return linprog(c, A_eq=A, b_eq=rhs, bounds=(0, None), method="highs",
            options={"threads":1,"time_limit":max(.01,deadline-time.monotonic()),
                     "primal_feasibility_tolerance":1e-9,"dual_feasibility_tolerance":1e-9})

def audit(A, rhs, f):
    return float(np.max(np.abs(A@f-rhs),initial=0)), float(max(0,-np.min(f,initial=0)))

def enumerate_paths(g, obs, deadline):
    """Enumerate all source-to-positive-OD paths, including exits at intermediate
    destinations; ANON_TURN excludes any zero-observation turn."""
    seen=0
    for k, o, terms, order, adj, count in g.groups["full"]:
        stack=[(o,())]
        while stack:
            u,p=stack.pop()
            if u in terms:
                yield (k,u,p)
                seen+=1
                if seen%2048==0: check_time(deadline)
            for e,v in reversed(adj.get(u,())):
                if obs.kind=="ANON_TURN" and p and (p[-1],e) not in obs.sensor:
                    continue
                stack.append((v,p+(e,)))
        check_time(deadline)

class Obs:
    def __init__(self,g,x,weights,Q,a,b,kind,patterns=(),values=()):
        self.g=g; self.kind=kind; self.a=a; self.b=b
        self.links={int(e):j for j,e in enumerate(np.flatnonzero(x>0))}
        self.od={ij:len(self.links)+j for j,ij in enumerate(sorted(weights))}
        base=len(self.links)+len(self.od)
        self.sensor={tuple(p):base+j for j,p in enumerate(patterns)}
        self.patterns=list(map(tuple,patterns))
        self.win_by_len=defaultdict(dict)
        if kind=="WIN32":
            for p,r in self.sensor.items(): self.win_by_len[len(p)][p]=r
        self.rhs=np.array([int(x[e])*SCALE/Q for e in self.links]+
            [int(weights[ij])*SCALE/Q for ij in self.od]+list(values),dtype=float)
        self.od_rhs={ij:self.rhs[r] for ij,r in self.od.items()}
        self.shape=len(self.rhs)

    def column(self,key):
        k,d,p=key
        rows=[self.od[k,d]]+[self.links[e] for e in p]
        if self.kind=="ANON_TURN":
            for pair in zip(p,p[1:]):
                r=self.sensor.get(pair)
                if r is None: return None
                rows.append(r)
        elif self.kind=="WIN32":
            for L,mapping in self.win_by_len.items():
                for j in range(len(p)-L+1):
                    r=mapping.get(p[j:j+L])
                    if r is not None: rows.append(r)
        return sorted(rows),int(self.a in p and self.b in p)

class Columns:
    """Compact CSC arrays, no dense path matrix. No duplicate edges in DAG path."""
    def __init__(self,obs,max_nnz):
        self.obs=obs; self.idx=array("i"); self.ptr=array("i",[0])
        self.score=array("b"); self.max_nnz=max_nnz
    def add(self,key):
        col=self.obs.column(key)
        if col is None: return False
        rows,h=col
        if len(self.idx)+len(rows)>self.max_nnz: raise Budget("matrix_nnz_cap")
        self.idx.extend(rows); self.ptr.append(len(self.idx)); self.score.append(h)
        return True
    def matrix(self):
        return csc_matrix((np.ones(len(self.idx)),np.frombuffer(self.idx,dtype=np.int32).copy(),
            np.frombuffer(self.ptr,dtype=np.int32).copy()),shape=(self.obs.shape,len(self.score)))
    def c(self): return np.asarray(self.score,dtype=float)

def side_lp(c,A,rhs,sign,deadline):
    res=lp(sign*c,A,rhs,deadline)
    result={"solver_status":int(res.status),"message":str(res.message)}
    if not res.success: return result|{"status":"time_limit" if res.status==1 else "solver_failed"}
    eq,neg=audit(A,rhs,res.x)
    if eq>PRIMAL_TOL or neg>PRIMAL_TOL:
        return result|{"status":"primal_audit_failed","eq_res_scaled":eq,"neg_res_scaled":neg}
    return result|{"status":"optimal","endpoint_pp":float(sign*res.fun/100),
        "eq_res_scaled":eq,"neg_res_scaled":neg,"iterations":int(res.nit)}

def endpoints(out,lo,hi):
    out["min_side"]=lo; out["max_side"]=hi
    if lo["status"]=="optimal" and hi["status"]=="optimal":
        l,h=lo["endpoint_pp"],hi["endpoint_pp"]
        if h<l-GAP_TOL_PP: return out|{"status":"inconsistent_endpoints"}
        return out|{"status":"optimal","lp_lo_pp":l,"lp_hi_pp":h,"lp_width_pp":max(0,h-l)}
    return out|{"status":"unresolved"}

def explicit(obs,limits):
    st=time.monotonic(); deadline=st+limits["build_seconds"]
    full=int(obs.g.counts["full"])
    out={"full_routes":full}
    if full>limits["max_paths"]:
        return out|{"status":"path_count_cap_precheck","max_paths":limits["max_paths"],"wall_s":0.0}
    cols=Columns(obs,limits["max_nnz"])
    try:
        for p in enumerate_paths(obs.g,obs,deadline):
            cols.add(p)
        A=cols.matrix(); c=cols.c(); built=time.monotonic()
        out.update(vars=A.shape[1],rows=A.shape[0],nnz=A.nnz,build_s=built-st)
        lo=side_lp(c,A,obs.rhs,1,time.monotonic()+limits["lp_seconds"])
        hi=side_lp(c,A,obs.rhs,-1,time.monotonic()+limits["lp_seconds"])
        out=endpoints(out,lo,hi)
        out["lp_s"]=time.monotonic()-built
    except Budget as e:
        out.update(status=str(e),vars=len(cols.score),nnz=len(cols.idx))
    return out|{"wall_s":time.monotonic()-st}

def pricing(obs,y,sign,deadline):
    """Full-DAG shortest reduced-cost path for EVERY OD. No sampled pricing.
    State = (previous edge or Aho-Corasick state, 2-bit risk mask).
    For phase I sign=0, no risk state is needed. Returns best rc incl. OD dual."""
    from dual_bundle import MultiAutomaton
    mac=MultiAutomaton(obs.patterns) if obs.kind=="WIN32" and obs.patterns else None
    lcost={e:-float(y[r]) for e,r in obs.links.items()}
    scost={p:-float(y[r]) for p,r in obs.sensor.items()}
    wcost=[scost[p] for p in obs.patterns]
    result={}
    expand=0
    for k,o,terms,order,adj,_ in obs.g.groups["full"]:
        check_time(deadline)
        oe={e for lst in adj.values() for e,_ in lst}
        track=bool(sign and obs.a in oe and obs.b in oe)
        turn=obs.kind=="ANON_TURN"
        use_mac=mac is not None and any(e in oe for p in obs.patterns for e in p)
        root=(-1 if turn else 0,0)
        dp={o:{root:0.0}}
        predecessor={}
        for u in order:
            states=dp.get(u)
            if not states: continue
            if u in terms:
                state=min(states,key=lambda s:states[s]+sign*(s[1]==3))
                rc=states[state]+sign*(state[1]==3)-y[obs.od[k,u]]
                cur=u; ss=state; trail=[]
                while cur!=o or ss!=root:
                    cur,ss,e=predecessor[(cur,ss)]
                    trail.append(e)
                result[(k,u)]=(float(rc),(k,u,tuple(reversed(trail))))
            for e,v in adj.get(u,()):
                eb=((1 if e==obs.a else 0)|(2 if e==obs.b else 0)) if track else 0
                dst=dp.setdefault(v,{})
                for (old,bm),cost in states.items():
                    extra=lcost[e]; nxt=0
                    if turn:
                        nxt=e
                        if old>=0:
                            val=scost.get((old,e))
                            if val is None: continue
                            extra+=val
                    elif use_mac:
                        nxt,hits=mac.step(old,e)
                        extra+=sum(wcost[j] for j in hits)
                    ns=(nxt,bm|eb); nc=cost+extra
                    if nc<dst.get(ns,math.inf):
                        dst[ns]=nc; predecessor[v,ns]=(u,(old,bm),e)
                    expand+=1
                if expand%8192==0: check_time(deadline)
    if result.keys()!=obs.od.keys(): raise ValueError("pricing OD coverage mismatch")
    return result,expand

def cg(obs,ref_paths,n,limits):
    """Dantzig-Wolfe RMP. Phase I uses equality +/- artificials; objective
    phase uses NO artificials. One best negative column per OD per round."""
    st=time.monotonic(); deadline=st+limits["cg_seconds"]
    cols=Columns(obs,limits["max_nnz"]); keys=set()
    history=[]; side_results={}
    def add(p):
        if p in keys: return False
        if len(keys)>=limits["cg_max_cols"]: raise Budget("cg_column_cap")
        if cols.add(p): keys.add(p); return True
        return False
    def iterate(phase,sign):
        maxiter=limits["cg_iterations"]
        latest={"status":"iteration_cap"}
        I=eye(obs.shape,format="csc")
        for it in range(1,maxiter+1):
            tick=time.monotonic(); check_time(deadline)
            A=cols.matrix(); c=cols.c()*sign
            if phase=="phase1":
                AA=hstack([A,I,-I],format="csc")
                cc=np.r_[np.zeros(A.shape[1]),np.ones(2*obs.shape)]
            else: AA=A; cc=c
            res=lp(cc,AA,obs.rhs,deadline)
            if not res.success:
                return {"status":"time_limit" if res.status==1 else "rmp_failed",
                        "message":str(res.message),"iterations":it}
            eq,neg=audit(AA,obs.rhs,res.x)
            if eq>PRIMAL_TOL or neg>PRIMAL_TOL:
                return {"status":"primal_audit_failed","eq_res_scaled":eq,"neg_res_scaled":neg}
            if phase=="phase1" and res.fun<=PRIMAL_TOL:
                history.append(dict(phase=phase,iteration=it,columns=A.shape[1],
                     artificial_l1_scaled=float(res.fun),wall_s=time.monotonic()-tick))
                return {"status":"feasible","iterations":it,"artificial_l1_scaled":float(res.fun)}
            y=np.asarray(res.eqlin.marginals)
            t0=time.monotonic()
            priced,states=pricing(obs,y,0 if phase=="phase1" else sign,deadline)
            price_s=time.monotonic()-t0
            minrc=min(rc for rc,p in priced.values())
            # Correct all OD dual prices down using the global cheapest rc.
            # Valid in exact arithmetic; floating estimate, not integer certificate.
            dual=float(y@obs.rhs+sum(obs.od_rhs[ij]*min(0.,rc)
                                     for ij,(rc,p) in priced.items()))
            gap=float(max(0,res.fun-dual))
            candidates=[p for rc,p in priced.values() if rc < -RC_TOL and p not in keys]
            rec=dict(phase=phase,iteration=it,columns=A.shape[1],objective_scaled=float(res.fun),
                corrected_dual_scaled=dual,min_reduced_cost=minrc,gap_pp=gap/100,
                price_s=price_s,pricing_transitions=states,new_columns=len(candidates),
                primal_eq_res_scaled=eq,wall_s=time.monotonic()-tick)
            history.append(rec)
            latest={"status":"iteration_cap","iterations":it,"columns":A.shape[1],
                    "rmp_endpoint_pp":float(sign*res.fun/100) if sign else None,
                    "corrected_dual_endpoint_pp":float(sign*dual/100) if sign else None,
                    "numerical_gap_pp":gap/100,"min_reduced_cost":minrc,
                    "eq_res_scaled":eq,"neg_res_scaled":neg}
            if phase!="phase1" and minrc>=-RC_TOL and gap/100<=GAP_TOL_PP:
                return latest|{"status":"optimal","endpoint_pp":float(sign*res.fun/100)}
            if not candidates:
                return latest|{"status":"phase1_unresolved" if not sign else "pricing_stalled"}
            for p in candidates: add(p)
        return latest
    try:
        for k,p,_ in ref_paths:
            k=int(k); p=tuple(map(int,p)); d=int(n.v[p[-1]]) if p else int(n.origins[k])
            if (k,d) in obs.od: add((k,d,p))
        init=len(keys)
        phase1=iterate("phase1",0)
        side_results["phase1"]=phase1
        if phase1["status"]!="feasible":
            out={"status":"phase1_unresolved"}
        else:
            # Reuse generated columns from feasible initial pool and min-side in max-side.
            lo=iterate("min",1); side_results["min_side"]=lo
            hi=iterate("max",-1); side_results["max_side"]=hi
            out=endpoints({},lo,hi)
        out["initial_columns"]=init
    except Budget as e:
        out={"status":str(e)}
    return out|side_results|{"wall_s":time.monotonic()-st,"vars":len(keys),
            "rows":obs.shape,"nnz":len(cols.idx),"history":history}

def logadd(a,b):
    if a==-math.inf: return b
    if b==-math.inf: return a
    if a<b: a,b=b,a
    return a+math.log1p(math.exp(b-a))

class Entropy:
    """Standard global maximum path entropy under fixed OD and total links.
    Dual: min sum_od (q/Q) log Z_od(lambda) + (x/Q)^T lambda.
    The graph DP is exact mathematically, no path enumeration, float arithmetic."""
    def __init__(self,g,x,weights,Q):
        self.g=g; self.x=np.asarray(x,dtype=float)/Q
        self.active=np.flatnonzero(x>0); self.m=len(x)
        self.groups=[]
        self.weights={ij:q/Q for ij,q in weights.items()}
        for k,o,terms,order,adj,_ in g.groups["full"]:
            inc=defaultdict(list)
            for u,arcs in adj.items():
                for e,v in arcs: inc[v].append((e,u))
            nodes=[u for u in order if u==o or u in inc]
            self.groups.append((k,o,terms,nodes,inc,adj))
        self.preconditioner=1/np.sqrt(np.maximum(self.x[self.active],1e-5))

    def forward(self,lam,group):
        k,o,terms,nodes,inc,adj=group
        alpha={o:0.0}
        for v in nodes:
            if v==o: continue
            av=-math.inf
            for e,u in inc[v]:
                av=logadd(av,alpha[u]-lam[e])
            alpha[v]=av
        return alpha

    def evaluate(self,lam):
        predicted=np.zeros(self.m)
        logz=0.
        for group in self.groups:
            k,o,terms,nodes,inc,adj=group
            alpha=self.forward(lam,group)
            mass={u:self.weights[k,u] for u in terms}
            logz+=sum(self.weights[k,u]*alpha[u] for u in terms)
            for v in reversed(nodes):
                mv=mass.get(v,0.)
                if v==o or not mv: continue
                for e,u in inc[v]:
                    flow=mv*math.exp(min(0.,alpha[u]-lam[e]-alpha[v]))
                    predicted[e]+=flow; mass[u]=mass.get(u,0.)+flow
        return float(logz+lam@self.x),self.x-predicted,predicted,float(logz+lam@predicted)

    def fit(self,limits):
        st=time.monotonic(); deadline=st+limits["meue_seconds"]
        best=None; objbest=None; evaluations=0
        def fun(t):
            nonlocal best,objbest,evaluations
            check_time(deadline)
            lam=np.zeros(self.m); lam[self.active]=t*self.preconditioner
            value,grad,pred,H=self.evaluate(lam)
            if not math.isfinite(value) or not np.all(np.isfinite(grad)): raise ValueError("nonfinite MEUE")
            residual=float(np.max(np.abs(grad),initial=0))*100
            evaluations+=1
            if objbest is None or value<objbest: objbest=value
            if best is None or residual<best[0]:
                best=(residual,lam.copy(),value,H,pred.copy())
            return value,grad[self.active]*self.preconditioner
        opt=None; opt_status="time_budget"
        try:
            opt=minimize(fun,np.zeros(len(self.active)),method="L-BFGS-B",jac=True,
                    options={"maxiter":limits["meue_iterations"],"maxfun":limits["meue_iterations"]*3,
                             "ftol":1e-15,"gtol":1e-10,"maxcor":20,"maxls":40})
            opt_status=str(opt.message)
        except Budget: pass
        if best is None: return {"status":"no_iterate","wall_s":time.monotonic()-st},None
        residual,lam,value,H,pred=best
        # Residual is a numerical constraint audit, NOT a rigorous feasible flow certificate.
        converged=residual<=limits["meue_link_tol_pp"]
        return {"status":"link_residual_pass" if converged else "link_residual_fail",
                "best_link_max_abs_pp":residual,"normalized_link_l1":float(np.sum(np.abs(pred-self.x))),
                "dual_objective":value,"best_dual_objective":objbest,
                "conditional_path_entropy_nats":H,"solver_success":bool(opt is not None and opt.success),
                "solver_message":opt_status,"iterations":int(opt.nit) if opt is not None else None,
                "evaluations":evaluations,"wall_s":time.monotonic()-st},lam

    def risk(self,lam,a,b):
        total=0.
        for group in self.groups:
            k,o,terms,nodes,inc,adj=group
            oe={e for arcs in adj.values() for e,_ in arcs}
            if a not in oe or b not in oe: continue
            alpha=self.forward(lam,group)
            masked={o:[0.,-math.inf,-math.inf,-math.inf]}
            for u in nodes:
                mu=masked.get(u)
                if mu is None: continue
                if u in terms and mu[3]>-math.inf:
                    total+=self.weights[k,u]*math.exp(min(0.,mu[3]-alpha[u]))
                for e,v in adj.get(u,()):
                    eb=(1 if e==a else 0)|(2 if e==b else 0)
                    dst=masked.setdefault(v,[-math.inf]*4)
                    for bm,val in enumerate(mu):
                        if val>-math.inf: dst[bm|eb]=logadd(dst[bm|eb],val-lam[e])
        return 100*total

