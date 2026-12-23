"""Complete route incidence model for the declared finite support.
All observations are integer counts in units 2**(-bits), derived from a
single strictly positive reference on R_ref. LP variables remain continuous.
"""
from collections import defaultdict
from dataclasses import dataclass
import hashlib,json
import numpy as np
from scipy.sparse import coo_matrix
from traffic_core import Network,require

def read(p):return json.loads(p.read_text(encoding="utf8"))
def npz(p):
    with np.load(p,allow_pickle=False) as f:return {k:f[k] for k in f.files}
def identity(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()

def reference_paths(n,z,r,cap):
    E=r['edge_flow'];v=r['capacity'];rr=r['row'];cc=r['col'];ptr=r['ptr']
    result={}
    for k,o in enumerate(n.origins):
        adj=defaultdict(list)
        for j in range(ptr[k],ptr[k+1]):
            if v[j]>0:adj[int(rr[j])].append((int(cc[j]),float(v[j])))
        for a in np.flatnonzero((E[k]>0)&(n.u==o)):
            pile=[((int(a),),float(E[k,a]))]
            while pile:
                p,m=pile.pop();e=p[-1]
                for g,w in adj[e]:
                    f=m*(w/E[k,e])
                    if g==n.m:
                        key=(k,p)
                        require(key not in result and f>0,"reference duplicate/underflow")
                        result[key]=float(f)
                        if len(result)>cap:raise OverflowError("reference path cap")
                    else:
                        require(g not in p and n.u[g]==n.v[e],"reference illegal turn")
                        pile.append((p+(g,),f))
    require(result,"empty reference routes")
    # Verify reconstruction of all original origin edge/turn/exit flows.
    ee=np.zeros_like(E);od=np.zeros_like(z['q']);tt=defaultdict(float)
    for (k,p),f in result.items():
        ee[k,list(p)]+=f;od[n.origins[k],n.v[p[-1]]]+=f
        for a,b in zip(p,p[1:]+(n.m,)):tt[k,a,b]+=f
    er=max(float(np.max(abs(ee-E))),float(np.max(abs(od-z['q']))),
           max(abs(tt[k,int(rr[j]),int(cc[j])]-v[j]) for k in range(n.nr) for j in range(ptr[k],ptr[k+1])))
    tol=max(1e-6,1e-8*float(z['q'].sum()))
    require(er<=tol,"reference reconstruction does not match stored OD/edge/turn counts")
    return result,er

def expanded_paths(n,z,r,ref,slack,cap):
    """Arc-wise reduced-cost slack, UNION reference arcs. Not a total route-cost filter."""
    D=z['distance_labels'];cs=n.costs(z['x']);oo=z['arc_origins'];ee=z['arc_edges']
    result=[];counts=[];full=[];selected_edges=0
    for k,o in enumerate(n.origins):
        orig=int(o);d=D[k];edges=ee[oo==k].astype(int)
        require(np.all(d[n.v[edges]]>d[n.u[edges]]),"non-DAG original arcs")
        require(np.all((n.u[edges]>=n.first-1)|(n.u[edges]==o)) and np.all(n.v[edges]!=o),"invalid centroid/source arc")
        red=d[n.u[edges]]+cs[edges]-d[n.v[edges]]
        sel=edges[(red<=slack)|(r['edge_flow'][k,edges]>0)]
        selected_edges+=len(sel)
        terminal=set(map(int,np.flatnonzero(z['q'][o]>0)))
        order=list(map(int,np.argsort(d)[::-1]))
        def dag(es):
            adj=defaultdict(list)
            for e in es:adj[int(n.u[e])].append(int(e))
            ct=[0]*n.n
            for v in order:ct[v]=int(v in terminal)+sum(ct[int(n.v[e])] for e in adj[v])
            return adj,ct
        _,count0=dag(edges);adj,ct=dag(sel)
        full.append(count0[orig]);counts.append(ct[orig])
        if sum(counts)>cap:raise OverflowError(f"expanded route cap {cap}; already counted {sum(counts)}; no truncation")
        start=len(result);stack=[(orig,())]
        while stack:
            u,p=stack.pop()
            if u in terminal:
                require(p,"self OD route")
                result.append((k,p))
            for e in adj[u]:
                dest=int(n.v[e])
                if ct[dest]>0:stack.append((dest,p+(e,)))
        require(len(result)-start==ct[orig],"enumeration/DP mismatch")
    require(len(result)==len(set(result)),"expanded duplicate")
    require(set(ref).issubset(set(result)),"reference routes lost in expanded support")
    return sorted(result),sum(full),selected_edges

@dataclass
class Model:
    paths:list
    weights:np.ndarray
    A:object
    M:object
    labels:list
    levels:np.ndarray
    patterns:list
    b:np.ndarray
    Q:int
    audit:dict

def make_model(paths,weights,ends,m,audit=None):
    """Rows: OD, aggregate links, aggregate physical turns, origin turns/exits.
    Window rows represent counts over ALL origins and ALL legal paths.
    """
    rl={};pl={};ar=[];ac=[];mr=[];mc=[]
    def put(rows,cols,lookup,label,j):
        i=lookup.setdefault(label,len(lookup));rows.append(i);cols.append(j)
    for j,(k,p) in enumerate(paths):
        require(len(p)==len(set(p)),"non-simple path")
        put(ar,ac,rl,(0,k,int(ends[p[-1]])),j)
        for e in p:put(ar,ac,rl,(0,e),j)
        for a,b in zip(p,p[1:]):
            put(ar,ac,rl,(1,a,b),j)
            put(ar,ac,rl,(2,k,a,b),j)
        put(ar,ac,rl,(2,k,p[-1],m),j)
        for h in range(3,7):
            for i in range(len(p)-h+1):put(mr,mc,pl,p[i:i+h],j)
    # Deterministic sorted row order (reference hash matches Stage5A).
    labels=sorted(rl);patterns=sorted(pl,key=lambda p:(len(p),p))
    def matrix(rows,cols,lookup,keys):
        inv=np.empty(len(keys),np.int64)
        for i,key in enumerate(keys):inv[lookup[key]]=i
        A=coo_matrix((np.ones(len(rows),np.int64),(inv[np.asarray(rows,dtype=np.int64)],np.asarray(cols,dtype=np.int64))),shape=(len(keys),len(paths))).tocsr()
        require(np.all(A.data==1),"repeated incidence")
        return A
    A=matrix(ar,ac,rl,labels);M=matrix(mr,mc,pl,patterns)
    w=np.asarray(weights,np.int64);Q=sum(map(int,w))
    require(0<Q<2**52 and np.all(w>=0),"unsafe count units")
    b=A@w
    return Model(paths,w,A,M,labels,np.array([k[0] for k in labels]),patterns,b,Q,audit or {})

def load_model(data,stage3,network,slack,bits,cap):
    z=npz(stage3/'observation.npz');r=npz(stage3/'reference_continuation_markov.npz')
    n=Network(data,network)
    require(np.array_equal(z['q']>0,n.qoff>0),"OD support mismatch")
    ref,err=reference_paths(n,z,r,cap)
    paths,full,edges=expanded_paths(n,z,r,ref,slack,cap)
    U=2**bits
    w=np.array([max(1,round(ref[p]*U)) if p in ref else 0 for p in paths],np.int64)
    mod=make_model(paths,w,n.v,n.m)
    new_od=np.zeros_like(z['q']);new_link=np.zeros(n.m)
    for row,b in zip(mod.labels,mod.b):
        if row[0]==0:
            if len(row)==2:new_link[row[1]]=b/U
            else:new_od[n.origins[row[1]],row[2]]=b/U
    q=float(z['q'].sum());quant_error=sum(abs(wi/U-ref.get(p,0.)) for p,wi in zip(paths,w))
    mod.audit=dict(network_links=n.m,reference_routes=len(ref),expanded_routes=len(paths),full_original_DAG_routes=full,selected_origin_arcs=edges,
                   arc_slack=slack,scale=U,Q_original=q,Q_quantized=mod.Q/U,
                   reference_reconstruction_max_volume=err,quantization_path_L1_volume=quant_error,
                   OD_L1_volume=float(abs(new_od-z['q']).sum()),link_L1_volume=float(abs(new_link-z['x']).sum()),
                   OD_max_volume=float(abs(new_od-z['q']).max()),link_max_volume=float(abs(new_link-z['x']).max()),
                   rows=mod.A.shape[0],windows=len(mod.patterns),incidence_nnz=mod.A.nnz,window_nnz=mod.M.nnz,
                   model_sha256=identity([(k,p,int(wi)) for (k,p),wi in zip(paths,w)]))
    require(mod.audit['OD_max_volume']<=max(1e-6,1e-8*q)+quant_error,"quantized OD drift too large")
    require(mod.audit['link_max_volume']<=max(1e-6,1e-8*q)+quant_error,"quantized link drift too large")
    return mod

def tier(mod,support,level):
    rows=np.flatnonzero(mod.levels<=level)
    cols=np.flatnonzero(mod.weights>0) if support=='ref' else np.arange(len(mod.paths))
    A=mod.A[rows][:,cols].tocsc()
    b=mod.b[rows]
    # Every route appears in one OD row. Nonnegative 0/1 row incidence bounds it.
    ub=np.minimum.reduceat(b[A.indices],A.indptr[:-1])
    keep=ub>0;cols=cols[keep];ub=ub[keep];A=A[:,keep].tocsr()
    nz=np.asarray(A.getnnz(axis=1)>0)
    require(np.all(b[~nz]==0),"positive observation row lost")
    A=A[nz];b=b[nz];rows=rows[nz]
    require(np.array_equal(A@mod.weights[cols],b),"reference feasibility")
    return dict(A=A,b=b,ub=ub,cols=cols,rows=rows,M=mod.M[:,cols].tocsr())
