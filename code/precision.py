"""Exact integer observations on origin DAGs, and cost-gap affine bounds."""
from collections import defaultdict
from fractions import Fraction
import math,time,warnings
import numpy as np
from scipy.optimize import linprog,OptimizeWarning
from traffic_core import require
from implicit_dag import Graph
from risk_lp import DAGObservation,dag_arcs,observe_gap
from model import reference_paths

UNIT=2**30
PRICE=10**9
D=PRICE*1024
STATE_CAP=3_000_000
TERM_CAP=128
def rat(f):return [str(f.numerator),str(f.denominator)]
def unrat(x):return Fraction(int(x[0]),int(x[1]))
def ceilq(x):return -(-x.numerator//x.denominator)

def apportion(total,weights):
    """Exact largest-remainder rounding of positive floating weights.
    IEEE float ratios have power-of-two denominators; Python ints preserve
    integer sums even when counts are close to the 2^52 budget."""
    total=int(total)
    if total==0:return [0]*len(weights)
    require(len(weights)>0 and all(math.isfinite(float(x)) and x>=0 for x in weights),'invalid split')
    ratios=[float(x).as_integer_ratio() for x in weights]
    common=max(d for _,d in ratios);ws=[p*(common//d) for p,d in ratios];W=sum(ws)
    if W==0:return [total]+[0]*(len(ws)-1)
    pairs=[divmod(total*w,W) for w in ws];out=[a for a,b in pairs]
    for j in sorted(range(len(ws)),key=lambda j:(-pairs[j][1],j))[:total-sum(out)]:out[j]+=1
    require(sum(out)==total and min(out)>=0,'integer apportionment')
    return out

def rounding(n,q,oo,ee,d,f):
    """Reverse-topological rounding of origin flows to exact OD marginals.
    No path enumeration. Counts may alter aggregate link observations slightly;
    that change must be measured, never silently treated as original x."""
    flow=np.zeros(len(ee),np.int64);fallback=0;gaps=0
    for k,o0 in enumerate(n.origins):
        o=int(o0);ids=np.flatnonzero(oo==k)
        adj=defaultdict(list);incoming=defaultdict(list)
        for j in ids:
            e=int(ee[j]);adj[int(n.u[e])].append(int(j))
        order=list(map(int,np.argsort(d[k])))
        reachable={o}
        for u in order:
            if u not in reachable:continue
            for j in adj[u]:
                v=int(n.v[ee[j]]);reachable.add(v);incoming[v].append(j)
        mass=[0]*n.n
        for dest in np.flatnonzero(q[o]>0):
            require(int(dest) in reachable,'unreachable positive OD')
            mass[int(dest)]=int(q[o,dest])
        for v in reversed(order):
            m=mass[v]
            if v==o or m==0:continue
            js=incoming[v];require(js,'missing incoming DAG arc')
            weights=[max(0.,float(f[j])) for j in js]
            if not any(weights):fallback+=m;gaps+=1
            for j,w in zip(js,apportion(m,weights)):
                flow[j]=w;mass[int(n.u[ee[j]])]+=w
        require(mass[o]==sum(map(int,q[o])),'source mass mismatch')
    return flow,dict(fallback_volume=fallback/UNIT,fallback_nodes=gaps)

def audit(n,q,oo,ee,d,w):
    require(q.dtype==w.dtype==np.int64 and np.all(q>=0) and np.all(w>=0),'integer nonnegative flow')
    require(q.shape==(n.z,n.z) and not np.any(np.diag(q)) and np.array_equal(q>0,n.qoff>0),'OD support')
    require(0<int(q.sum())<2**52,'count scale')
    require(len(oo)==len(ee)==len(w) and np.all((oo>=0)&(oo<n.nr)) and np.all((ee>=0)&(ee<n.m)),'arc indices')
    require(len(set(zip(oo.tolist(),ee.tolist())))==len(oo),'duplicate arcs')
    u=n.u[ee];v=n.v[ee]
    require(np.all(d[oo,v]>d[oo,u]) and np.all((u>=n.first-1)|(u==n.origins[oo])) and np.all(v!=n.origins[oo]),'illegal origin DAG')
    bal=np.zeros((n.nr,n.n),np.int64)
    np.add.at(bal,(oo,u),w);np.add.at(bal,(oo,v),-w)
    want=np.zeros_like(bal);want[:,:n.z]=-q[n.origins];want[np.arange(n.nr),n.origins]+=q[n.origins].sum(1)
    require(np.array_equal(bal,want),'exact OD balance failed')
    x=np.zeros(n.m,np.int64);np.add.at(x,ee,w)
    return x

def original_reference(n,z,r):
    # Exactly reproduce Stage6C baseline per-path dyadic rounding; no need
    # to enumerate the expanded zero-weight route library.
    paths,err=reference_paths(n,z,r,50000)
    q=np.zeros((n.z,n.z),np.int64);oo=z['arc_origins'];ee=z['arc_edges']
    w=np.zeros(len(ee),np.int64);idx={(int(k),int(e)):i for i,(k,e) in enumerate(zip(oo,ee))}
    for (k,p),m in paths.items():
        v=max(1,round(m*UNIT));q[n.origins[k],n.v[p[-1]]]+=v
        for e in p:w[idx[k,e]]+=v
    return q,w

def archive(n,z,r,baseline=False):
    oo=z['arc_origins'];ee=z['arc_edges'];d=z['distance_labels']
    if baseline:q,w=original_reference(n,z,r);meta=dict(reference='Stage6C_path_rounding')
    else:
        q=np.rint(z['q']*UNIT).astype(np.int64)
        w,meta=rounding(n,q,oo,ee,d,r['edge_flow'][oo,ee]);meta['reference']='archive_origin_integer_rounding'
    x=audit(n,q,oo,ee,d,w)
    meta.update(od_round_max=float(np.max(np.abs(q/UNIT-z['q']))),
                link_relative_l1=float(np.abs(x/UNIT-z['x']).sum()/z['x'].sum()))
    return dict(q=q,oo=oo,ee=ee,d=d,w=w,x=x,raw_x=z['x']),meta

def project(n,q,x,limit):
    """Try one feasibility LP, then one link-L1 projection LP, on a new
    distance-increasing DAG. Integer rounding is independently audited."""
    oo,ee,d=dag_arcs(n,x,n.costs(x));obs=DAGObservation(n,x,oo,ee,d)
    st=time.monotonic()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',OptimizeWarning)
        lp=linprog(np.zeros(len(ee)),A_eq=obs.A,b_eq=obs.b,
                   bounds=np.column_stack((np.zeros(len(ee)),obs.ub)),method='highs-ipm',
                   options=dict(time_limit=limit,threads=1,primal_feasibility_tolerance=1e-9,dual_feasibility_tolerance=1e-9))
    meta=dict(fit_status=int(lp.status),fit_seconds=time.monotonic()-st,lp_calls=1)
    f=None
    if lp.success:
        tmp=lp.x*obs.unit
        if obs.audit_base(tmp)[1]['ok']:f=tmp
    if f is None:
        f,aux=obs.projection(limit);meta.update(projection=aux,lp_calls=2)
    if f is None:return None,meta
    w,rd=rounding(n,q,oo,ee,d,np.maximum(0,f))
    xx=audit(n,q,oo,ee,d,w)
    drift=float(np.abs(xx/UNIT-x).sum()/x.sum())
    meta.update(**rd,link_relative_l1=drift,reference='rounded_DAG_fit')
    # Don't treat an appreciably modified link-flow observation as a
    # convergence-controlled checkpoint of the solver.
    if drift>1e-5:
        meta['status']='projection_drift_exceeds_budget';return None,meta
    return dict(q=q,oo=oo,ee=ee,d=d,w=w,x=xx,raw_x=x),meta

def full_graph(n,q,oo,ee,d,x):
    """Generalization of Stage6C full graph. Pruning zero observed links
    and vertices with no OD destination does not remove feasible paths."""
    g=Graph.__new__(Graph);g.n=n;g.z={};rows=[]
    for k,o0 in enumerate(n.origins):
        o=int(o0);term=set(map(int,np.flatnonzero(q[o]>0)));order=list(map(int,np.argsort(d[k])))
        adj=defaultdict(list)
        for e in ee[(oo==k)&(x[ee]>0)]:adj[int(n.u[e])].append((int(e),int(n.v[e])))
        cnt=[0]*n.n
        for u in reversed(order):cnt[u]=int(u in term)+sum(cnt[v] for _,v in adj[u])
        require(cnt[o]>0,'origin route support empty')
        # Retain reachability from origin AND reachability to a terminal.
        reach={o};out={}
        for u in order:
            if u not in reach:continue
            out[u]=[(e,v) for e,v in adj[u] if cnt[v]>0]
            reach.update(v for e,v in out[u])
        require(term<=reach,'positive OD unreachable')
        rows.append((k,o,term,order,out,cnt[o]))
    g.groups={'full':rows};g.counts={'full':sum(r[-1] for r in rows)}
    return g

def price_info(n,g,q,x):
    # Evaluate BPR at the *audited quantized* aggregate x. Round only to
    # define an arbitrary integer price; the bound itself is exact.
    c=[int(a) for a in np.rint(n.costs(x/UNIT)*PRICE)]
    require(min(c)>0,'price scale')
    distances={}
    for k,o,term,order,adj,_ in g.groups['full']:
        ds={o:0}
        for u in order:
            if u not in ds:continue
            for e,v in adj.get(u,[]):
                a=ds[u]+c[e]
                if a<ds.get(v,10**100):ds[v]=a
        for d in term:distances[k,d]=ds[d]
    S=sum(int(a)*b for a,b in zip(x,c))-sum(int(q[n.origins[k],j])*v for (k,j),v in distances.items())
    require(S>=0,'negative exact price excess')
    return c,distances,S

def legal_cert(n,q,cert,a,b):
    require(isinstance(cert['den'],int) and cert['den']>0,'den')
    seen=set()
    for lab,v in cert['terms']:
        t=tuple(lab);require(t not in seen and isinstance(v,int),'certificate coefficient');seen.add(t)
        if t[0]=='link':require(len(t)==2 and 0<=t[1]<n.m,'link term')
        elif t[0]=='od':require(len(t)==3 and 0<=t[1]<n.nr and 0<=t[2]<n.n,'OD term')
        elif t[0]=='window':
            p=t[1:];require(3<=len(p)<=6 and len(set(p))==len(p) and all(0<=e<n.m for e in p) and not(a in p and b in p),'window term')
            require(all(n.v[i]==n.u[j] for i,j in zip(p,p[1:])),'window not contiguous')
        else:raise ValueError('unsupported observation')

def adjusted(cert,c,dists,k,side):
    # Graph residual := y^T B - den*r. Positive side maximizes
    # D*h-k*E; negative side minimizes D*h+k*E.
    z=defaultdict(int);sign=-1 if side=='pos' else 1
    for l,v in cert['terms']:z[tuple(l)]+=D*v
    if k:
        for e,v in enumerate(c):z['link',e]+=sign*k*v
        for (i,j),v in dists.items():z['od',i,j]-=sign*k*v
    terms=[[list(l),v] for l,v in sorted(z.items()) if v]
    m=sum(l[0]=='window' for l,v in terms)
    return dict(den=cert['den']*D,terms=terms,windows=m,base=len(terms)-m)

def affine_side(g,c,dists,S,Q,cert,a,b,k,side):
    dp=g.check(adjusted(cert,c,dists,k,side),a,b,'full',STATE_CAP,TERM_CAP)
    if 'minimum' not in dp:return dict(k=k,side=side,status='inconclusive',dp=dp)
    # Safe clipped intercept. Both sides may have nonzero intercept after transfer.
    rho=max(0,dp['maximum'] if side=='pos' else -dp['minimum'])
    intercept=Fraction(100*rho,D*cert['den'])
    gap=Fraction(100*k*S,D*cert['den']*Q)
    return dict(k=k,side=side,status='certified',rho=str(rho),intercept=rat(intercept),gap=rat(gap),
                bound=rat(intercept+gap),dp=dp)

def combine(pos,neg):
    if pos['status']!='certified' or neg['status']!='certified':return dict(status='trivial_upper',upper=rat(Fraction(100)),intercept=None,gap=None)
    i=unrat(pos['intercept'])+unrat(neg['intercept']);s=unrat(pos['gap'])+unrat(neg['gap'])
    return dict(status='certified',upper=rat(min(Fraction(100),i+s)),intercept=rat(i),gap=rat(s))

def slope_grid(k):
    base=k or 10240
    return sorted({0,k,*[ceilq(Fraction(base)*a) for a in (Fraction(1,4),Fraction(1,2),Fraction(1),Fraction(2),Fraction(4),Fraction(16))]})

def evaluate(g,c,dists,S,Q,record):
    cert=record['certificate'];a,b=record['a'],record['b']
    ks=record['slopes'];out={}
    for side in ('pos','neg'):
        k=ks[side];rows=[affine_side(g,c,dists,S,Q,cert,a,b,j,side) for j in slope_grid(k)]
        fixed=next(x for x in rows if x['k']==k)
        good=[x for x in rows if x['status']=='certified']
        best=min(good,key=lambda x:(unrat(x['bound']),x['k'])) if good else fixed
        out[side]=dict(fixed=fixed,best=best,grid=rows)
    # A zero-slope exact pointwise identity in both directions is an
    # exact-zero proof, even if the fixed donor slopes were nonzero.
    fixed=combine(out['pos']['fixed'],out['neg']['fixed'])
    adaptive=combine(out['pos']['best'],out['neg']['best'])
    return dict(pair_id=record['pair_id'],a=a,b=b,fixed=fixed,adaptive=adaptive,sides=out,
                dp_calls=sum(len(x['grid']) for x in out.values()))
