"""Stage 10.1 persistent HiGHS CG and vectorized global MEUE.
Uses the SAME midpoint model and exact full-DAG numerical pricing as Stage10.
"""
from collections import defaultdict
import math,time
import numpy as np
from scipy.optimize import minimize
from baselines import Columns, Budget, check_time, audit, pricing, endpoints, Entropy
from baselines import PRIMAL_TOL, RC_TOL, GAP_TOL_PP

class PersistentMaster:
    """One HiGHS model per cell. Append path columns; retain simplex basis.
    Phase I uses +/- artificials; Phase II fixes them to zero permanently.
    """
    def __init__(self,obs,limits):
        import highspy as hs
        self.hs=hs; self.h=hs.Highs(); self.obs=obs
        self.cols=Columns(obs,limits["cg_max_nnz"]); self.keys=set()
        self.limits=limits; self.sign=0; self.phase="phase1"
        self.nr=obs.shape; self.na=2*self.nr; self.basis_valid_solves=0
        for k,v in {"output_flag":False,"threads":1,"solver":"simplex",
                    "simplex_strategy":1,"presolve":"off","random_seed":2026,
                    "primal_feasibility_tolerance":1e-9,
                    "dual_feasibility_tolerance":1e-9}.items():
            self.ok(self.h.setOptionValue(k,v),k)
        empty_i=np.empty(0,dtype=np.int32); empty_f=np.empty(0,dtype=float)
        self.ok(self.h.addRows(self.nr,obs.rhs,obs.rhs,0,
                np.zeros(self.nr,dtype=np.int32),empty_i,empty_f),"addRows")
        self.ok(self.h.addCols(self.na,np.ones(self.na),np.zeros(self.na),
                np.full(self.na,hs.kHighsInf),self.na,np.arange(self.na,dtype=np.int32),
                np.tile(np.arange(self.nr,dtype=np.int32),2),
                np.r_[np.ones(self.nr),-np.ones(self.nr)]),"artificials")
    def ok(self,status,label):
        if status==self.hs.HighsStatus.kError:
            raise RuntimeError(f"HiGHS {label}: {status}")
    def add(self,paths):
        start= len(self.cols.score)
        off=len(self.cols.idx)
        batch=[];seen=set();nnz=off
        for key in paths:
            if key in self.keys or key in seen:continue
            col=self.obs.column(key)
            if col is None:continue
            rows,score=col;nnz+=len(rows)
            if len(self.keys)+len(batch)>=self.limits["cg_max_cols"]:raise Budget("cg_column_cap")
            if nnz>self.limits["cg_max_nnz"]:raise Budget("cg_matrix_nnz_cap")
            batch.append((key,rows,score));seen.add(key)
        for key,rows,score in batch:
            self.cols.idx.extend(rows);self.cols.ptr.append(len(self.cols.idx));self.cols.score.append(score)
            self.keys.add(key)
        count=len(self.cols.score)-start
        if not count:return 0
        # Copy slices before subsequent append (array buffer references prevent resizing).
        starts=np.frombuffer(self.cols.ptr,dtype=np.int32)[start:-1].copy()-off
        idx=np.frombuffer(self.cols.idx,dtype=np.int32)[off:].copy()
        costs=np.asarray(self.cols.score,dtype=float)[start:]*self.sign
        self.ok(self.h.addCols(count,costs,np.zeros(count),np.full(count,self.hs.kHighsInf),
                len(idx),starts,idx,np.ones(len(idx))),"append path columns")
        return count
    def set_phase(self,phase,sign):
        if self.phase=="phase1" and phase!="phase1":
            aa=np.arange(self.na,dtype=np.int32)
            zeros=np.zeros(self.na)
            self.ok(self.h.changeColsBounds(self.na,aa,zeros,zeros),"fix all artificials")
            self.ok(self.h.changeColsCost(self.na,aa,zeros),"zero artificial costs")
        self.phase=phase;self.sign=sign
        count=len(self.keys)
        if count:
            self.ok(self.h.changeColsCost(count,np.arange(self.na,self.na+count,dtype=np.int32),
                    self.cols.c()*sign),"change path objective")
    def solve(self,deadline):
        check_time(deadline)
        self.ok(self.h.setOptionValue("time_limit",max(.001,float(deadline-time.monotonic()))),"time limit")
        basis_before=bool(getattr(self.h.getBasis(),"valid",False))
        self.basis_valid_solves+=int(basis_before)
        t0=time.monotonic()
        rc=self.h.run(); status=self.h.getModelStatus()
        info=self.h.getInfo()
        rec={"simplex_iterations":int(info.simplex_iteration_count),"rmp_s":time.monotonic()-t0,
             "basis_valid_before":basis_before,"basis_valid_after":bool(getattr(self.h.getBasis(),"valid",False)),
             "solver_message":str(status)}
        if status!=self.hs.HighsModelStatus.kOptimal:
            rec["status"]="time_limit" if status==self.hs.HighsModelStatus.kTimeLimit else "rmp_failed"
            return rec,None,None
        self.ok(rc,"solve optimal")
        sol=self.h.getSolution()
        f=np.asarray(sol.col_value,dtype=float); y=np.asarray(sol.row_dual,dtype=float)
        if len(f)!=self.na+len(self.keys) or len(y)!=self.nr or not (np.isfinite(f).all() and np.isfinite(y).all()):
            raise RuntimeError("Invalid HiGHS primal/dual")
        art=f[:self.na]; ff=f[self.na:]
        art_l1=float(np.sum(np.abs(art)))
        # Solver row activity includes artificials. Remove them to audit true constraints.
        row=np.asarray(sol.row_value,dtype=float)
        eq=float(np.max(np.abs(row-self.obs.rhs),initial=0))
        real_eq=float(np.max(np.abs(row-art[:self.nr]+art[self.nr:]-self.obs.rhs),initial=0))
        neg=float(max(0,-np.min(f,initial=0)))
        objective=float(art.sum()) if self.phase=="phase1" else float(self.sign*(self.cols.c()@ff))
        rec.update(status="optimal",eq_res_scaled=eq,real_eq_res_scaled=real_eq,
                   neg_res_scaled=neg,artificial_l1_scaled=art_l1,objective_scaled=objective)
        return rec,ff,y
    def independent_audit(self,ff):
        # Materialize sparse matrix only at a putative phase/endpoint success.
        return audit(self.cols.matrix(),self.obs.rhs,ff)

def cg_persistent(obs,ref_paths,n,limits,master_factory=PersistentMaster):
    """Persistent master + the same full-DAG minimum reduced-cost oracle.
    No feasible status without independent sparse-matrix audit; no exact claims
    for floating dual correction. Save all completed iterations at timeout."""
    st=time.monotonic();deadline=st+limits["cg_seconds"]
    master=master_factory(obs,limits)
    history=[]; sides={}; init=0
    def iterate(phase,sign):
        master.set_phase(phase,sign)
        latest={"status":"iteration_cap","iterations":0}
        for it in range(1,limits["cg_iterations"]+1):
            tick=time.monotonic()
            try: rec,f,y=master.solve(deadline)
            except Budget:
                return latest|{"status":"time_budget"}
            rec.update(phase=phase,iteration=it,columns=len(master.keys),elapsed_s=time.monotonic()-st)
            if rec["status"]!="optimal":
                history.append(rec)
                return latest|{"status":rec["status"],"solver_message":rec.get("solver_message"),"iterations":it}
            if rec["eq_res_scaled"]>PRIMAL_TOL or rec["neg_res_scaled"]>PRIMAL_TOL:
                history.append(rec)
                return {"status":"primal_audit_failed","iterations":it,"eq_res_scaled":rec["eq_res_scaled"]}
            if phase=="phase1" and rec["artificial_l1_scaled"]<=PRIMAL_TOL:
                ee,neg=master.independent_audit(f)
                rec.update(independent_eq_scaled=ee,independent_neg_scaled=neg)
                history.append(rec)
                return {"status":"feasible" if max(ee,neg)<=PRIMAL_TOL else "primal_audit_failed",
                        "iterations":it,"artificial_l1_scaled":rec["artificial_l1_scaled"],
                        "independent_eq_scaled":ee,"independent_neg_scaled":neg}
            if phase!="phase1" and (rec["artificial_l1_scaled"]>PRIMAL_TOL or rec["real_eq_res_scaled"]>PRIMAL_TOL):
                history.append(rec);return {"status":"artificial_or_real_residual_failed","iterations":it}
            try:
                t0=time.monotonic()
                priced,states=pricing(obs,y,sign,deadline)
                rec["price_s"]=time.monotonic()-t0
            except Budget:
                history.append(rec|{"pricing_status":"time_budget"})
                return latest|{"status":"time_budget","iterations":it}
            minrc=min(rc for rc,p in priced.values())
            dual=float(y@obs.rhs+sum(obs.od_rhs[ij]*min(0.,rc) for ij,(rc,p) in priced.items()))
            # For phase I this is only a search diagnostic (artificial variables
            # do not enforce OD equalities on the real-column subflow).
            gap=float(max(0,rec["objective_scaled"]-dual))
            candidates=[p for rc,p in priced.values() if rc<-RC_TOL and p not in master.keys]
            rec.update(min_reduced_cost=minrc,corrected_dual_scaled=dual,gap_pp=gap/100,
                       pricing_transitions=states,new_columns=len(candidates),wall_s=time.monotonic()-tick)
            history.append(rec)
            latest={"status":"iteration_cap","iterations":it,"columns":len(master.keys),
                    "rmp_endpoint_pp":sign*rec["objective_scaled"]/100 if sign else None,
                    "corrected_dual_endpoint_pp":sign*dual/100 if sign else None,
                    "numerical_gap_pp":gap/100,"min_reduced_cost":minrc,
                    "eq_res_scaled":rec["eq_res_scaled"],"neg_res_scaled":rec["neg_res_scaled"]}
            if phase!="phase1" and minrc>=-RC_TOL and gap/100<=GAP_TOL_PP:
                eq,neg=master.independent_audit(f)
                rec.update(independent_eq_scaled=eq,independent_neg_scaled=neg)
                if max(eq,neg)>PRIMAL_TOL:
                    return latest|{"status":"primal_audit_failed"}
                return latest|{"status":"optimal","endpoint_pp":sign*rec["objective_scaled"]/100,
                               "independent_eq_scaled":eq,"independent_neg_scaled":neg}
            if not candidates:
                return latest|{"status":"phase1_unresolved" if not sign else "pricing_stalled"}
            try:master.add(candidates)
            except Budget as e:return latest|{"status":str(e)}
        return latest
    try:
        initial=[]
        for k,p,_ in ref_paths:
            k=int(k);p=tuple(map(int,p));d=int(n.v[p[-1]]) if p else int(n.origins[k])
            if (k,d) in obs.od:initial.append((k,d,p))
        master.add(initial); init=len(master.keys)
        phase1=iterate("phase1",0);sides["phase1"]=phase1
        if phase1["status"]!="feasible":out={"status":"phase1_unresolved"}
        else:
            lo=iterate("min",1);sides["min_side"]=lo
            # If the shared deadline has elapsed, do not launch a fresh solve.
            if time.monotonic()>=deadline:hi={"status":"time_budget"}
            else:hi=iterate("max",-1)
            sides["max_side"]=hi
            out=endpoints({},lo,hi)
    except Budget as ex:out={"status":str(ex)}
    elapsed=time.monotonic()-st
    return out|sides|{"wall_s":elapsed,"vars":len(master.keys),"rows":obs.shape,
        "nnz":len(master.cols.idx),"initial_columns":init,"history":history,
        "rmp_backend":"highspy_persistent_simplex","basis_valid_solves":master.basis_valid_solves,
        "finished_within_240s":bool(out.get("status")=="optimal" and elapsed<=240),
        "total_simplex_iterations":sum(x.get("simplex_iterations",0) for x in history),
        "total_rmp_s":sum(x.get("rmp_s",0.) for x in history),
        "total_pricing_s":sum(x.get("price_s",0.) for x in history)}

class VectorEntropy(Entropy):
    """Identical dual/gradient, batching all origins by DAG topological depth.
    No path enumeration, no JIT/native dependency. Original risk DP retained."""
    def __init__(self,g,x,weights,Q):
        super().__init__(g,x,weights,Q)
        arcs=defaultdict(list);sources=[];terms=[];q=[];nstate=0
        for k,o,term,nodes,inc,adj in self.groups:
            ids={u:i+nstate for i,u in enumerate(nodes)}
            nstate+=len(nodes);sources.append(ids[o]);depth={o:0}
            for u in nodes:
                if u==o: continue
                depth[u]=max(depth[v]+1 for e,v in inc[u])
                for e,v in inc[u]:arcs[depth[u]].append((ids[v],ids[u],e))
            for u in sorted(term):terms.append(ids[u]);q.append(self.weights[k,u])
        self.ns=nstate;self.src=np.array(sources,dtype=np.int32)
        self.terminal=np.array(terms,dtype=np.int32);self.dem=np.array(q,dtype=float)
        self.layers=[];edge_parts=[];offset=0
        for depth in sorted(arcs):
            s,d,e=np.asarray(arcs[depth],dtype=np.int32).T.copy()
            self.layers.append((s,d,e,slice(offset,offset+len(e))))
            edge_parts.append(e);offset+=len(e)
        self.all_edges=np.concatenate(edge_parts) if edge_parts else np.empty(0,dtype=np.int32)
    def evaluate(self,lam):
        alpha=np.full(self.ns,-np.inf);alpha[self.src]=0.
        ew=-lam[self.all_edges]
        for src,dst,e,sl in self.layers:
            np.logaddexp.at(alpha,dst,alpha[src]+ew[sl])
        if not np.isfinite(alpha).all():raise ValueError("Unreachable state in vector DP")
        logz=float(self.dem@alpha[self.terminal])
        mass=np.zeros(self.ns);mass[self.terminal]=self.dem;flows=np.empty(len(ew))
        for src,dst,e,sl in reversed(self.layers):
            f=mass[dst]*np.exp(np.minimum(0.,alpha[src]+ew[sl]-alpha[dst]))
            flows[sl]=f;np.add.at(mass,src,f)
        predicted=np.bincount(self.all_edges,weights=flows,minlength=self.m)
        return float(logz+lam@self.x),self.x-predicted,predicted,float(logz+lam@predicted)
    def fit_warm(self,limits,initial_lambda):
        st=time.monotonic();deadline=st+limits["meue_seconds"]
        best=None;objbest=math.inf;evaluations=0;initial=None
        opt=None;msg="time_budget"
        initial_lambda=np.asarray(initial_lambda,dtype=float)
        if initial_lambda.shape!=(self.m,) or not np.isfinite(initial_lambda).all():
            raise ValueError("Warm-start lambda mismatch")
        def ev(t):
            nonlocal best,objbest,evaluations,initial
            check_time(deadline)
            lam=np.zeros(self.m);lam[self.active]=t*self.preconditioner
            val,grad,pred,H=self.evaluate(lam)
            if not math.isfinite(val) or not np.isfinite(grad).all():raise ValueError("Nonfinite MEUE values")
            res=float(np.max(np.abs(grad),initial=0))*100
            if initial is None:initial=res
            evaluations+=1
            objbest=min(objbest,val)
            if best is None or res<best[0]:best=(res,lam.copy(),val,H)
            return val,grad[self.active]*self.preconditioner
        t0=initial_lambda[self.active]/self.preconditioner
        try:
            opt=minimize(ev,t0,method="L-BFGS-B",jac=True,
              options={"maxiter":limits["meue_iterations"],"maxfun":limits["meue_iterations"]*3,
                       "ftol":1e-16,"gtol":1e-11,"maxcor":32,"maxls":50})
            msg=str(opt.message)
        except Budget:pass
        if best is None:return {"status":"no_iterate","wall_s":time.monotonic()-st},None
        # Prefer final optimizer iterate ONLY when formally successful and audited
        # at the tighter tolerance; otherwise keep best residual with clear label.
        chosen="best_residual";lam=best[1]
        if opt is not None and opt.success:
            final=np.zeros(self.m);final[self.active]=opt.x*self.preconditioner
            _,g,_,_=self.evaluate(final)
            if np.max(np.abs(g),initial=0)*100<=limits["meue_link_tol_pp"]:
                lam=final;chosen="solver_final"
        val,grad,pred,H=self.evaluate(lam)
        # Independent original scalar implementation checks vectorized final result.
        old_val,old_grad,old_pred,old_H=Entropy.evaluate(self,lam)
        discrepancy=float(np.max(np.abs(old_pred-pred),initial=0))*100
        residual=float(np.max(np.abs(old_grad),initial=0))*100
        if discrepancy>1e-8 or abs(old_val-val)>1e-10:
            status="vector_audit_failed"
        elif residual<=limits["meue_link_tol_pp"]:
            status="converged_and_residual_pass" if chosen=="solver_final" else "strict_residual_pass_only"
        elif residual<=limits["old_meue_link_tol_pp"]:
            status="old_residual_pass_only"
        else:status="residual_fail"
        return {"status":status,"wall_s":time.monotonic()-st,"selected_iterate":chosen,
            "solver_success":bool(opt is not None and opt.success),"solver_message":msg,
            "iterations":int(opt.nit) if opt is not None else None,"evaluations":evaluations,
            "initial_link_max_abs_pp":initial,"best_link_max_abs_pp":best[0],
            "selected_link_max_abs_pp":residual,"normalized_link_l1":float(np.sum(np.abs(old_grad))),
            "dual_objective":old_val,"best_dual_objective":objbest,
            "conditional_path_entropy_nats":old_H,"vector_scalar_link_diff_pp":discrepancy,
            "vector_scalar_objective_diff":abs(old_val-val),"warm_start":True,
            "states":self.ns,"origin_arcs":len(self.all_edges),"topological_layers":len(self.layers)},lam
