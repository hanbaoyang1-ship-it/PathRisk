"""Fixed-OD, fixed-link-flow co-exposure certificates on origin DAGs.

Each route is simple because all retained arcs strictly increase a fixed
origin-specific potential (baseline shortest-distance label). A binary state
tracks whether the earlier of two links was traversed. The later-link flow in
state 1 is exactly the joint-exposed trip volume. Nonexpanded origins cannot
co-traverse the two links. Only static fixed-route additive delay is modeled.
"""
from __future__ import annotations
import os
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS"):
    os.environ[k]="1"
import time
import warnings
import numpy as np
from scipy.optimize import linprog, OptimizeWarning
from scipy.sparse import coo_matrix, csr_matrix, hstack, vstack, eye
from traffic_core import require, solve

def lp(c,A,b,ub,limit):
    """Nonnegative bounded LP; result and conservative equality-dual bound."""
    start=time.perf_counter()
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore",category=OptimizeWarning,message="Unrecognized options detected.*")
        r=linprog(c,A_eq=A,b_eq=b,bounds=np.column_stack((np.zeros(len(ub)),ub)),
            method="highs",options=dict(time_limit=limit,threads=1,
                primal_feasibility_tolerance=1e-9,dual_feasibility_tolerance=1e-9))
    info=dict(status=int(r.status),message=str(r.message),seconds=time.perf_counter()-start,success=bool(r.success))
    if not r.success:
        return None,info
    x=np.asarray(r.x)
    y=np.asarray(r.eqlin.marginals)
    red=np.asarray(c-A.T@y)
    # For any feasible 0<=z<=ub and Az=b:
    # c'z >= y'b + sum_j ub_j min(0, c_j - (A'y)_j).
    # This recomputation tolerates small dual violations. Floating-point padding
    # is conservative engineering, not validated interval arithmetic.
    dual=float(y@b + np.minimum(red,0.)@ub)
    p=float(c@x)
    pad=1e-9*max(1.,abs(p),abs(dual),float(np.sum(np.abs(y*b))),float(np.sum(np.abs(np.minimum(red,0.)*ub))))
    dual-=pad
    eq=float(np.max(np.abs(A@x-b),initial=0.))
    bounds=float(max(0.,np.max(-x,initial=0.),np.max(x-ub,initial=0.)))
    info.update(primal=p,dual_lb=dual,primal_dual_gap=max(0.,p-dual),eq_residual_scaled=eq,bound_residual_scaled=bounds)
    if not np.all(np.isfinite(x)) or not np.isfinite(dual) or dual>p+1e-7*max(1.,abs(p)):
        info.update(success=False,message="invalid numerical LP solution")
        return None,info
    return x,info


def observe_gap(net,x,q=None):
    q=net.qoff if q is None else q
    c=net.costs(x)
    _,sp=net.aon(c,q)
    j=float(c@x); gap=(j-sp)/j
    return dict(tstt=j,relative_gap=float(gap),
        balance_error=float(np.max(np.abs(net.balance(x)-net.expected(q)))))


def dag_arcs(net,x,c):
    dist=net.shortest(c)[:,:net.n].copy()
    oi=[]; ei=[]
    for k,o in enumerate(net.origins):
        d=dist[k];d[o]=0.
        u,v=net.u,net.v
        mask=((u>=net.first-1)|(u==o)) & (v!=o) & (x>0) & np.isfinite(d[u]) & np.isfinite(d[v]) & (d[v]>d[u])
        edges=np.flatnonzero(mask)
        oi.extend([k]*len(edges));ei.extend(edges.tolist())
    return np.array(oi,dtype=np.int32),np.array(ei,dtype=np.int32),dist


class DAGObservation:
    def __init__(self,net,x,arc_o,arc_e,dist,base_flow=None):
        self.net=net
        self.x=np.asarray(x,dtype=float)
        self.o=np.asarray(arc_o,dtype=np.int32);self.e=np.asarray(arc_e,dtype=np.int32)
        self.d=np.asarray(dist,dtype=float)
        self.unit=max(1.,net.demand/10000)
        self.tol=max(1e-6,1e-9*net.demand)
        self.q=net.qoff[net.origins]
        self.odemand=self.q.sum(1)
        self.base_flow=base_flow
        require(len(self.o)==len(self.e)>0,"Empty origin DAG")
        require(np.all(self.d[self.o,net.v[self.e]]>self.d[self.o,net.u[self.e]]),"Non-DAG arc")
        self.groups=[np.flatnonzero(self.o==k) for k in range(net.nr)]
        self.edge_sets=[set(self.e[ii].tolist()) for ii in self.groups]
        self.adj=[]
        for ids in self.groups:
            adj={}
            for e in self.e[ids]:
                adj.setdefault(int(net.u[e]),[]).append(int(net.v[e]))
            self.adj.append(adj)
        self.ub=np.minimum(self.x[self.e],self.odemand[self.o])/self.unit
        n=net.n; m=net.m; nr=net.nr;k=n*nr
        col=np.arange(len(self.e))
        row=np.r_[self.o*n+net.u[self.e],self.o*n+net.v[self.e],k+self.e]
        self.A=coo_matrix((np.r_[np.ones(len(col)), -np.ones(len(col)), np.ones(len(col))],(row,np.tile(col,3))),shape=(k+m,len(col))).tocsr()
        B=np.zeros((nr,n));B[:,:net.z]=-self.q;B[np.arange(nr),net.origins]+=self.odemand
        self.B=B
        self.b=np.r_[B.ravel(),self.x]/self.unit

    def audit_base(self,flows,check_observation=True):
        net=self.net
        actual=np.bincount(self.e,weights=flows,minlength=net.m)
        n=net.n; k=n*net.nr
        bal=np.bincount(self.o*n+net.u[self.e],weights=flows,minlength=k)-np.bincount(self.o*n+net.v[self.e],weights=flows,minlength=k)
        balerr=float(np.max(np.abs(bal-self.B.ravel())))
        edgeerr=float(np.max(np.abs(actual-self.x)))
        neg=float(max(0.,-np.min(flows,initial=0.)))
        ok=balerr<=self.tol and neg<=self.tol and (not check_observation or edgeerr<=self.tol)
        return actual,dict(ok=bool(ok),origin_balance_error=balerr,edge_error=edgeerr,negative_flow=neg)

    def feasible(self,lp_time):
        z,meta=lp(np.zeros(len(self.e)),self.A,self.b,self.ub,lp_time)
        if z is None:return None,meta
        flow=z*self.unit
        x,m=self.audit_base(flow)
        meta.update(m)
        if not m["ok"]:return None,meta
        return flow,meta

    def projection(self,lp_time):
        """Minimum link-L1 deviation from original x, OD held exactly fixed."""
        net=self.net;nrows=net.nr*net.n; m=net.m
        # Sum origin flows - positive deviation + negative deviation = original x.
        ident=vstack([csr_matrix((nrows,m)),eye(m)],format="csr")
        A=hstack([self.A,-ident,ident],format="csr")
        ub=np.r_[self.odemand[self.o],np.full(m,net.demand)+self.x,np.full(m,net.demand)+self.x]/self.unit
        c=np.r_[np.zeros(len(self.e)),np.ones(2*m)]
        z,meta=lp(c,A,self.b,ub,lp_time)
        if z is None:return None,meta
        flow=z[:len(self.e)]*self.unit
        x,a=self.audit_base(flow,False)
        meta.update(a)
        if not a["ok"]:return None,meta
        meta.update(projection_relative_l1=float(np.abs(x-self.x).sum()/max(1.,self.x.sum())),
                    projection_max_abs=float(np.abs(x-self.x).max()))
        return flow,meta

    def expansion_order(self,a,b):
        """For every possible co-traversing origin, identify earlier/later link."""
        net=self.net; out={}
        for k,edges in enumerate(self.edge_sets):
            if a not in edges or b not in edges:continue
            da,db=self.d[k,net.u[a]],self.d[k,net.u[b]]
            if da==db:continue # strict increasing potential prevents both
            e,f=(a,b) if da<db else (b,a)
            start=int(net.v[e]); stop=int(net.u[f])
            if self.d[k,start]>self.d[k,stop]:continue
            # A necessary condition. Other infeasible arcs are handled by LP.
            if start!=stop:
                seen={start};stack=[start]; reachable=False
                while stack and not reachable:
                    v=stack.pop()
                    for u in self.adj[k].get(v,[]):
                        if u==stop:reachable=True;break
                        if u not in seen and self.d[k,u]<self.d[k,stop]:
                            seen.add(u);stack.append(u)
                if not reachable:continue
            out[k]=(e,f)
        return out

    def proportional_joint(self,a,b):
        """One feasible reference mixing law, not measured paths or claimed MEUE.

        For a fixed origin-edge witness, at each vertex split the incoming marked
        mass over outgoing arcs and OD exits in proportion to their known flows.
        This extends to a Markov route mixture on the DAG.
        """
        net=self.net; total=0.
        for k,(early,late) in self.expansion_order(a,b).items():
            ids=self.groups[k]; edges=self.e[ids]; flows=self.base_flow[ids]
            T=np.bincount(net.v[edges],weights=flows,minlength=net.n)
            T[net.origins[k]]+=self.odemand[k]
            marked=np.zeros(net.n)
            for idx in np.argsort(self.d[k,net.u[edges]],kind="stable"):
                e=int(edges[idx]);u=int(net.u[e]);v=int(net.v[e]);f=float(flows[idx])
                if e==early:
                    mark=f
                else:
                    mark=f*float(np.clip(marked[u]/T[u],0.,1.)) if T[u]>0 else 0.
                if e==late:total+=mark
                marked[v]+=mark
        return float(total)

    def local_turns(self,eligible):
        """Exact attainable turn interval with one FIXED origin-edge flow table.

        At a non-source node, free matching of incoming mass and outgoing mass
        (plus any OD sink mass) gives Frechet bounds for a specified turn.
        Acyclic support means independent local matchings extend to full routes.
        This is a constructive SUBSET of the full fixed-link-flow ambiguity set.
        """
        net=self.net
        require(self.base_flow is not None,"Missing witness")
        Z=np.zeros((net.nr,net.m));Z[self.o,self.e]=self.base_flow
        incoming=np.array([np.bincount(net.v,weights=row,minlength=net.n) for row in Z])
        incoming[np.arange(net.nr),net.origins]+=self.odemand  # source injection is an incoming pseudo-stream
        inc={};out={}
        for e in eligible:
            inc.setdefault(int(net.v[e]),[]).append(int(e))
            out.setdefault(int(net.u[e]),[]).append(int(e))
        rows=[]
        for v in sorted(inc.keys()&out.keys()):
            if v<net.first-1:continue
            for a in inc[v]:
                for b in out[v]:
                    if a==b or net.u[a]==net.v[b]:continue
                    # Include pseudo-incoming source supply and allow OD sink exits.
                    f,g=Z[:,a],Z[:,b];T=incoming[:,v]
                    lo=float(np.maximum(0.,f+g-T).sum())
                    hi=float(np.minimum(np.maximum(f,0.),np.maximum(g,0.)).sum())
                    if lo>hi+self.tol:raise ValueError("Local coupling bounds inconsistent")
                    hi=max(lo,hi)
                    mix=float(np.sum(np.divide(f*g,T,out=np.zeros_like(T),where=T>0)))
                    rows.append(dict(a=a,b=b,node=v+1,local_min=lo,local_max=hi,
                        local_width=max(0.,hi-lo),local_proportional_mix=mix,local_width_total_pp=100*max(0.,hi-lo)/net.demand,
                        local_width_pair_pct=100*max(0.,hi-lo)/max(1e-30,min(self.x[a],self.x[b]))))
        return rows


class PairLP:
    """Two-state, origin-specific sparse LP; full DAG support reused."""
    def __init__(self,obs,a,b):
        net=obs.net;self.obs=obs;self.a=int(a);self.b=int(b); n=net.n;nr=net.nr;m=net.m
        self.expand=obs.expansion_order(a,b)
        OD=2*nr*n+m
        rhs=np.zeros(OD+sum(np.count_nonzero(obs.q[k]) for k in self.expand))
        rows=[];cols=[];vals=[];ub=[];score=[]
        arc_o=[];arc_e=[];arc_in=[];arc_out=[];exit_o=[];exit_d=[];exit_state=[]
        cnt=0
        for k,ids in enumerate(obs.groups):
            edges=obs.e[ids]
            source=int(net.origins[k])
            row0=2*k*n
            if k not in self.expand:
                rhs[row0:row0+n]=obs.B[k]/obs.unit
                states=(0,); earlier=later=-1
            else:
                rhs[row0+source]=obs.odemand[k]/obs.unit
                states=(0,1);earlier,later=self.expand[k]
            for st in states:
                ends=np.where((st==0)&(edges==earlier),1,st)
                ar=np.arange(cnt,cnt+len(edges));cnt+=len(edges)
                rows.extend([row0+st*n+net.u[edges], row0+ends*n+net.v[edges], 2*nr*n+edges])
                cols.extend([ar,ar,ar]);vals.extend([np.ones(len(ar)),-np.ones(len(ar)),np.ones(len(ar))])
                ub.extend((np.minimum(obs.x[edges],obs.odemand[k])/obs.unit).tolist())
                score.extend(((st==1)&(edges==later)).astype(float).tolist())
                arc_o.extend([k]*len(edges));arc_e.extend(edges.tolist());arc_in.extend([st]*len(edges));arc_out.extend(ends.tolist())
        self.narc=cnt
        for k in self.expand:
            dest=np.flatnonzero(obs.q[k]>0)
            drows=np.arange(OD,OD+len(dest));OD+=len(dest)
            rhs[drows]=obs.q[k,dest]/obs.unit
            for st in (0,1):
                ar=np.arange(cnt,cnt+len(dest));cnt+=len(dest)
                rows.extend([2*k*n+st*n+dest,drows]);cols.extend([ar,ar]);vals.extend([np.ones(len(ar)),np.ones(len(ar))])
                ub.extend((obs.q[k,dest]/obs.unit).tolist());score.extend([0.]*len(dest))
                exit_o.extend([k]*len(dest));exit_d.extend(dest.tolist());exit_state.extend([st]*len(dest))
        rhs[2*nr*n:2*nr*n+m]=obs.x/obs.unit
        self.A=coo_matrix((np.concatenate(vals),(np.concatenate(rows),np.concatenate(cols))),shape=(len(rhs),cnt)).tocsr()
        self.rhs=rhs;self.ub=np.array(ub);self.score=np.array(score)
        self.arc_o=np.array(arc_o,dtype=np.int32); self.arc_e=np.array(arc_e,dtype=np.int32)
        self.arc_in=np.array(arc_in,dtype=np.int8);self.arc_out=np.array(arc_out,dtype=np.int8)
        self.exit_o=np.array(exit_o,dtype=np.int32);self.exit_d=np.array(exit_d,dtype=np.int32);self.exit_state=np.array(exit_state,dtype=np.int8)

    def optimize(self,sign,time_limit,max_gap):
        obs=self.obs;net=obs.net
        z,info=lp(self.score*sign,self.A,self.rhs,self.ub,time_limit)
        if z is None:return None,info
        f=z*obs.unit; a=f[:self.narc]; t=f[self.narc:]
        actual=np.bincount(self.arc_e,weights=a,minlength=net.m)
        edgeerr=float(np.max(np.abs(actual-obs.x)))
        eqerr=float(np.max(np.abs(self.A@z-self.rhs))*obs.unit)
        ub_err=float(max(np.max(-z,initial=0.),np.max(z-self.ub,initial=0.),0.)*obs.unit)
        n=net.n;k=n*net.nr
        bal=np.bincount(self.arc_o*n+net.u[self.arc_e],weights=a,minlength=k)-np.bincount(self.arc_o*n+net.v[self.arc_e],weights=a,minlength=k)
        balerr=float(np.max(np.abs(bal-obs.B.ravel())))
        exits=np.zeros((net.nr,net.z))
        np.add.at(exits,(self.exit_o,self.exit_d),t)
        exiterr=float(max([0.0]+[np.max(np.abs(exits[o]-obs.q[o])) for o in self.expand]))
        point=float(self.score@f)
        fre_lo=max(0.,obs.x[self.a]+obs.x[self.b]-net.demand);fre_hi=min(obs.x[self.a],obs.x[self.b])
        metrics=observe_gap(net,actual)
        ok=bool(max(edgeerr,eqerr,ub_err,balerr,exiterr)<=obs.tol and
                -1e-9<=metrics["relative_gap"]<=max_gap+1e-9 and fre_lo-obs.tol<=point<=fre_hi+obs.tol)
        info.update(audit_pass=ok,edge_max_abs_error=edgeerr,eq_max_abs_error=eqerr,bound_error=ub_err,
                    origin_balance_error=balerr,od_exit_error=exiterr,observation_gap=metrics["relative_gap"],
                    coexposure_point=point,objective_bound_volume=float(sign*info["dual_lb"]*obs.unit),
                    primal_dual_gap_volume=float(info["primal_dual_gap"]*obs.unit))
        if not ok:return None,info
        return f,info


def frechet(xa,xb,Q):
    return max(0.,float(xa+xb-Q)),float(min(xa,xb))


def distribution(xa,xb,Q,h,delay=1.):
    """Normalized probabilities for 0, 1, 2 equal additive delay units."""
    p2=h/Q;p1=(xa+xb-2*h)/Q;p0=1-p1-p2
    require(min(p0,p1,p2)>-1e-7,"Invalid probability")
    mean=(xa+xb)/Q*delay
    second=(p1+4*p2)*delay**2
    return dict(p0=float(p0),p1=float(p1),p2=float(p2),mean=float(mean),
                variance=float(max(0.,second-mean**2)),
                tail_conditional_affected=float(h/max(1e-30,xa+xb-h)))


def choose_observation(net,args):
    attempts=[]
    candidates=[]
    try:
        ref=net.reference()
        if ref is not None:
            x,c=ref; mt=observe_gap(net,x); err=float(np.max(np.abs(c-net.costs(x))/np.maximum(1.,np.abs(c))))
            mt["reference_cost_error"]=err
            if -1e-9<=mt["relative_gap"]<=args["obs_gap"] and mt["balance_error"]<=max(1e-6,1e-9*net.demand) and err<=1e-6:
                candidates.append(("reference_flow",x,mt))
            else:attempts.append(dict(source="reference_flow",rejected=True,metrics=mt))
    except Exception as e:attempts.append(dict(source="reference_flow",error=str(e)))
    # Prefer audited reference, otherwise solve; never substitute external trajectories.
    for iteration in range(2):
        if iteration==0 and not candidates:continue
        if iteration==1:
            x,sm=solve(net,net.qoff,target=args["gap"],max_iter=args["max_iter"])
            if sm["relative_gap"]>args["obs_gap"]:
                attempts.append(dict(source="nominal_solve",rejected=True,metrics=sm));break
            candidates=[("nominal_solve",x,sm)]
        for source,x,metrics in candidates:
            x=np.asarray(x,dtype=float)
            orig=x.copy();c=net.costs(orig)
            o,e,d=dag_arcs(net,orig,c)
            obj=DAGObservation(net,orig,o,e,d)
            f,met=obj.feasible(args["lp_time"])
            record=dict(source=source,metrics=metrics,variables=len(e),constraints=obj.A.shape[0],feasibility=met)
            if f is None and args["projection_max_l1"]>0:
                f,pm=obj.projection(args["lp_time"]);record["projection"]=pm
                if f is not None and pm["projection_relative_l1"]>args["projection_max_l1"]:f=None
            if f is not None:
                xx,ba=obj.audit_base(f,False); actual=observe_gap(net,xx)
                if -1e-9<=actual["relative_gap"]<=args["obs_gap"] and np.max(xx)<=net.demand+obj.tol:
                    final=DAGObservation(net,xx,o,e,d,base_flow=f)
                    _,audit=final.audit_base(f)
                    record.update(final_audit=audit,final_metrics=actual,relative_link_l1=float(np.abs(orig-xx).sum()/max(1.,orig.sum())),
                                  max_link_difference=float(np.abs(orig-xx).max()))
                    attempts.append(record)
                    if audit["ok"]:return final,orig,attempts
            attempts.append(record)
    return None,None,attempts
