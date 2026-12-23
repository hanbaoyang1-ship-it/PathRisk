"""TNTP parser and single-class Wardrop solver; only NumPy/SciPy required."""
import os
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS"):
    os.environ[k]="1"
import hashlib, json, math, re, time
from pathlib import Path
from functools import lru_cache
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.optimize import brentq

VERSION="1.0.0"
SUPPORTED=("SiouxFalls","Anaheim","Eastern-Massachusetts","Barcelona","Winnipeg","Chicago-Sketch")
def require(ok,msg):
    if not ok: raise ValueError(msg)
def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def atomic_json(p,obj):
    p=Path(p); p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name(p.name+".tmp")
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False,default=lambda x:x.item() if isinstance(x,np.generic) else (_ for _ in ()).throw(TypeError(type(x).__name__))),encoding="utf8")
    os.replace(tmp,p)
def atomic_npz(p,**kw):
    p=Path(p); p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name(p.name+".tmp")
    with tmp.open("wb") as f: np.savez_compressed(f,**kw)
    os.replace(tmp,p)
def tntp(p):
    meta={}; rows=[]; ended=False
    for line in Path(p).read_text(encoding="utf-8-sig").splitlines():
        line=line.strip()
        if not line: continue
        if line.startswith("<"):
            m=re.match(r"<([^>]+)>\s*(.*)",line)
            if m:
                meta[m[1].strip().upper()]=m[2].strip()
                if m[1].strip().upper()=="END OF METADATA": ended=True
            continue
        if line.startswith("~"): continue
        require(ended,"Missing END OF METADATA: "+str(p))
        rows.append(line)
    require(ended,"Missing END OF METADATA: "+str(p))
    return meta,rows

def discover(root,name):
    require(name in SUPPORTED,"Unreviewed network: "+name)
    folder=Path(root)/name
    nets=[p for p in folder.glob("*_net.tntp") if (folder/(p.name[:-9]+"_trips.tntp")).is_file()]
    require(len(nets)==1,"Expected exactly one net/trips pair: "+str(folder))
    n=nets[0]; pre=n.name[:-9]; t=folder/(pre+"_trips.tntp"); f=folder/(pre+"_flow.tntp")
    return n,t,f if f.is_file() else None

class Network:
    def __init__(self,root,name):
        self.name=name
        npath,tpath,self.reference_path=discover(root,name)
        self.files=[npath,tpath]+([self.reference_path] if self.reference_path else [])
        meta,rows=tntp(npath)
        self.n=int(meta["NUMBER OF NODES"]); self.z=int(meta["NUMBER OF ZONES"]); self.first=int(meta["FIRST THRU NODE"])
        self.m=int(meta["NUMBER OF LINKS"])
        a=np.array([[float(x) for x in row.split("~")[0].replace(";"," ").split()] for row in rows])
        require(a.shape==(self.m,10) and np.all(np.isfinite(a)),"Invalid network rows")
        require(1<=self.z<=self.n and 1<=self.first<=self.n+1,"Bad metadata")
        require(np.all(a[:,:2]==np.floor(a[:,:2])),"Noninteger node ids")
        self.u=a[:,0].astype(np.int32)-1; self.v=a[:,1].astype(np.int32)-1
        require(np.all((self.u>=0)&(self.u<self.n)&(self.v>=0)&(self.v<self.n)&(self.u!=self.v)),"Bad node id or self-loop")
        require(len(set(zip(self.u,self.v)))==self.m,"Parallel links unsupported")
        self.cap=a[:,2].copy(); self.length=a[:,3].copy(); self.t0=a[:,4].copy(); self.b=a[:,5].copy(); self.p=a[:,6].copy()
        require(np.all(self.cap>0) and np.all(self.t0>0) and np.all(self.b>=0) and np.all(self.p>=0) and np.all(self.length>=0),"Invalid BPR/zero cost; strict positive costs needed for DAG")
        require(not np.any((self.p==0)&(self.b!=0)),"B>0 power=0 requires explicit review")
        require(np.all(a[:,8]==0),"Nonzero toll unsupported")
        self.p[self.p==0]=4.0
        self.distance_weight=.04 if name=="Chicago-Sketch" else 0.
        self.fixed=self.t0+self.distance_weight*self.length
        self.cost_unit="generalized travel cost" if self.distance_weight else "TNTP travel time"
        meta,rows=tntp(tpath)
        require(int(meta["NUMBER OF ZONES"])==self.z,"Zone mismatch")
        q=np.zeros((self.z,self.z)); seen=set(); o=None
        for row in rows:
            mt=re.fullmatch(r"Origin\s+(\d+)",row,re.I)
            if mt:
                o=int(mt[1])-1; require(0<=o<self.z,"Origin ID"); continue
            require(o is not None,"Missing Origin")
            for item in row.split(";"):
                if not item.strip(): continue
                d,val=item.split(":"); d=int(d)-1; val=float(val)
                require(0<=d<self.z and (o,d) not in seen and np.isfinite(val) and val>=0,"Bad OD row")
                seen.add((o,d)); q[o,d]=val
        require(np.isclose(q.sum(),float(meta["TOTAL OD FLOW"]),rtol=1e-6,atol=.01),"OD total mismatch")
        self.q=q; self.qoff=q.copy(); np.fill_diagonal(self.qoff,0.)
        self.origins=np.flatnonzero(self.qoff.sum(1)>0).astype(np.int32)
        require(len(self.origins)>0,"No off-diagonal demand")
        self.nr=len(self.origins); self.demand=float(self.qoff.sum())
        # Restricted centroids are sinks for everybody except their own cloned source.
        # Incoming arcs keep original head; original centroid has no outgoing arcs.
        self.sources=self.origins.copy()
        restricted=np.flatnonzero(self.origins<self.first-1)
        self.sources[restricted]=self.n+np.arange(len(restricted))
        self.nn=self.n+len(restricted)
        src_map=np.arange(self.n,dtype=np.int32); src_map[self.origins]=self.sources
        U=src_map[self.u]
        mask=(self.u>=self.first-1)|np.isin(self.u,self.origins)
        ids=np.flatnonzero(mask); order=np.lexsort((self.v[ids],U[ids])); self.arc_ids=ids[order]
        self.U=U[self.arc_ids]; self.V=self.v[self.arc_ids]
        indptr=np.r_[0,np.cumsum(np.bincount(self.U,minlength=self.nn))]
        self.indptr=indptr
        require(self.nn<=3000,"Large network out of Stage0 scope")
        self.eid=np.full((self.nn,self.nn),-1,dtype=np.int32)
        self.eid[self.U,self.V]=self.arc_ids
        self.oi,self.di=np.nonzero(self.qoff[self.origins,:]>0)
        self.oi=self.oi.astype(np.int32); self.di=self.di.astype(np.int32)
    def costs(self,x,cap=None):
        cap=self.cap if cap is None else cap
        return self.fixed+self.t0*self.b*(np.maximum(x,0)/cap)**self.p
    def objective(self,x,cap=None):
        cap=self.cap if cap is None else cap
        return float(x@self.fixed+np.sum(self.t0*self.b*x*(np.maximum(x,0)/cap)**self.p/(self.p+1)))
    def hess(self,x,cap):
        h=np.zeros(self.m); mask=self.b>0
        if np.any((self.p[mask]<1)&(x[mask]<=0)): return None
        h[mask]=self.t0[mask]*self.b[mask]*self.p[mask]/cap[mask]*(np.maximum(x[mask],0)/cap[mask])**(self.p[mask]-1)
        return h if np.all(np.isfinite(h)) else None
    def shortest(self,c,predecessors=False):
        require(np.all(np.isfinite(c)) and np.all(c>0),"Invalid costs")
        graph=csr_matrix((np.asarray(c)[self.arc_ids],self.V,self.indptr),shape=(self.nn,self.nn))
        res=dijkstra(graph,directed=True,indices=self.sources,return_predecessors=predecessors)
        dist=res[0] if predecessors else res
        require(np.all(np.isfinite(dist[self.oi,self.di])),"Unreachable positive OD")
        return res
    def aon(self,c,q,verify=True):
        dist,pred=self.shortest(c,True)
        oi=self.oi; nodes=self.di.copy(); weights=q[self.origins[oi],nodes].copy()
        keep=weights>0; oi=oi[keep]; nodes=nodes[keep]; weights=weights[keep]
        target=float(weights@dist[oi,nodes])
        y=np.zeros(self.m)
        for _ in range(self.nn):
            if len(nodes)==0:break
            prev=pred[oi,nodes]
            require(np.all(prev>=0),"Broken predecessor")
            ids=self.eid[prev,nodes]; require(np.all(ids>=0),"Predecessor edge missing")
            y+=np.bincount(ids,weights=weights,minlength=self.m)
            keep=prev!=self.sources[oi]
            oi=oi[keep]; nodes=prev[keep]; weights=weights[keep]
        else: require(len(nodes)==0,"Predecessor cycle")
        if verify: require(abs(float(y@c)-target)<=1e-10*max(1.,target),"AON cost mismatch")
        return y,target
    def balance(self,x):
        return np.bincount(self.u,weights=x,minlength=self.n)-np.bincount(self.v,weights=x,minlength=self.n)
    def expected(self,q):
        b=np.zeros(self.n); b[:self.z]=q.sum(1)-q.sum(0)
        return b
    def reference(self):
        if self.reference_path is None: return None
        data={}
        for line in self.reference_path.read_text(encoding="utf-8-sig").splitlines():
            p=line.split()
            if not p or p[0].lower()=="from": continue
            require(len(p)==4,"Bad reference row")
            u,v=int(p[0])-1,int(p[1])-1; x,c=map(float,p[2:])
            require((u,v) not in data and np.isfinite(x) and x>=0 and np.isfinite(c),"Bad reference value")
            data[u,v]=(x,c)
        require(set(data)==set(zip(self.u,self.v)),"Reference edge mismatch")
        x,c=np.array([data[u,v] for u,v in zip(self.u,self.v)]).T
        return x,c

@lru_cache(maxsize=2)
def cached_network(root,name):return Network(root,name)

def _conjugate(x,y,prev,older,eta,h):
    """Safeguarded feasible target blend; standard conjugate FW acceleration."""
    if prev is None or h is None or not 1e-12<eta<1-1e-10:return y
    def dot(a,b):return float((a*h)@b)
    def ratio(num,den,a,b):
        norm=math.sqrt(max(0.,dot(a,a)))*math.sqrt(max(0.,dot(b,b)))
        return num/den if abs(den)>max(1e-300,1e-12*norm) and np.isfinite(num/den) else None
    z,v=prev-x,y-x
    def cfw():
        a=ratio(dot(z,v),dot(z,y-prev),z,y-prev)
        if a is None:return y
        a=float(np.clip(a,0.,.999)); return (1-a)*y+a*prev
    if older is None:return cfw()
    w=older-prev; u=z+(1-eta)*w
    mu=ratio(-dot(u,v),dot(u,w),u,w); nu=ratio(-dot(z,v),dot(z,z),z,z)
    if mu is None or nu is None:return cfw()
    mu=max(0.,mu); nu=max(0.,nu+mu*eta/(1-eta))
    if not np.isfinite(mu+nu) or mu+nu>1e8:return cfw()
    return (y+nu*prev+mu*older)/(1+mu+nu)

def solve(net,q,cap=None,x_init=None,target=1e-7,max_iter=2500,method="bfw"):
    """Feasible-start convex combinations only. x_init MUST be path-feasible for q."""
    cap=net.cap if cap is None else np.asarray(cap)
    start=time.perf_counter(); cpu=time.process_time()
    # Candidate OD support never changes in Stage0.
    require(np.all(q>=0) and np.all(q[net.q==0]==0),"Invalid support")
    x=net.aon(net.fixed,q)[0] if x_init is None else np.array(x_init,dtype=float,copy=True)
    require(np.min(x)>=-1e-9 and np.max(np.abs(net.balance(x)-net.expected(q)))<=max(1e-6,1e-9*net.demand),"Infeasible aggregate warm start")
    prev=older=None; last_eta=0.; reset=0
    for it in range(max_iter+1):
        c=net.costs(x,cap); y,sptt=net.aon(c,q)
        J=float(x@c); g=J-sptt
        require(J>0 and g>=-1e-9*J,"Negative gap / infeasible assignment")
        gap=max(0.,g)/J
        if gap<=target or it==max_iter:break
        z=y if method=="fw" else _conjugate(x,y,prev,older,last_eta,net.hess(x,cap))
        d=z-x; der0=float(c@d)
        if der0>=-max(1e-15,1e-10*max(0.,g)):
            z=y; d=z-x; der0=float(c@d); prev=older=None; reset+=1
        der1=float(d@net.costs(z,cap))
        eta=1. if der1<=0 else (0. if der0>=0 else brentq(lambda s:float(d@net.costs(x+s*d,cap)),0.,1.,xtol=1e-12))
        new=(1-eta)*x+eta*z
        require(net.objective(new,cap)<=net.objective(x,cap)+1e-10*max(1.,net.objective(x,cap)),"Line search increased potential")
        older,prev,last_eta=prev,z,eta
        x=new
    require(np.max(np.abs(net.balance(x)-net.expected(q)))<=max(1e-5,1e-8*net.demand),"Final balance error")
    # Positive numerical padding for roundoff; not interval-arithmetic proof.
    pad=1e-11*max(1.,abs(J))
    return x,dict(tstt=J,shortest_cost=sptt,fw_gap_abs=max(0.,g),relative_gap=gap,
                  potential=net.objective(x,cap),iterations=it,converged=bool(gap<=target),
                  resets=reset,wall_seconds=time.perf_counter()-start,cpu_seconds=time.process_time()-cpu,
                  float_pad=pad)

def cost_interval(net,x,cap,metrics):
    """Convex value secants. V(s)=min potential at demand s*q.
    F(x)-FWgap <= V(1); F((1±h)x) upper-bound V(1±h).
    Equilibrium travel cost J* is a subgradient of V at s=1.
    Intersect all bounds. Conditional on feasible start/float accuracy.
    """
    F=metrics["potential"]; pad=metrics["float_pad"]; low=F-metrics["fw_gap_abs"]-pad
    lo=0.; hi=float("inf"); hlo=hhi=0.
    for h in np.geomspace(1e-6,.2,45):
        a=(low-net.objective(x*(1-h),cap)-pad)/h
        b=(net.objective(x*(1+h),cap)+pad-low)/h
        if a>lo:lo,hlo=float(a),float(h)
        if b<hi:hi,hhi=float(b),float(h)
    require(np.isfinite(hi) and lo<=hi,"Invalid numerical interval")
    return dict(j_lower=lo,j_upper=hi,j_interval_width=hi-lo,h_lower=hlo,h_upper=hhi)
