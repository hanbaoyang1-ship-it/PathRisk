"""Exact full-simple-path bounds for frozen Stage9D D1 sensor observations."""
from collections import defaultdict, deque
from fractions import Fraction as F
import numpy as np
from traffic_core import require
from precision import UNIT,rat,unrat
from stage9d_core import MARKOV_M,exact_markov_turns_and_windows
from stage8_core import exact_anon_turn_dp
from stage9b2_core import exact_window_dp,legal_windows
from geometry import allowed,adjacency,dijkstra,cost_bounds,global_gap
from noise_audit import pattern_value
from expanded import build,upper_pair,exact_side

THRESH=F(1,100000)
class CapacityLimit(Exception):pass

def sensor_data(W,d,t):
    n,z,g,*_=W
    bw=[tuple(map(int,p)) for p in d['blind_windows']]
    legal_windows(n,bw,t['a'],t['b'])
    require(len(set(bw))==len(bw),'duplicate windows')
    tl,th,wl,wh=exact_markov_turns_and_windows(n,z['q'],z['oo'],z['ee'],z['w'],bw)
    flows=[{} for _ in range(n.nr)];incoming=[defaultdict(int) for _ in range(n.nr)]
    for k,e,f in zip(z['oo'].tolist(),z['ee'].tolist(),z['w'].tolist()):
        if f>0:
            flows[k][e]=f;incoming[k][int(n.v[e])]+=f
    # Exact values only needed for masks, not for every potentially enormous turn RHS.
    if t['mode']=='ANON_TURN':
        art=d['artifacts']['anon_turn']; patterns=sorted(tl)
        require(set(tl)==set(th) and all(th[p]>0 for p in patterns),'turn support mismatch')
        lo=[F(tl[p],MARKOV_M) for p in patterns];hi=[F(th[p],MARKOV_M) for p in patterns]
        masks={}
    else:
        exact=[pattern_value(n,z,p,flows,incoming) for p in bw]
        require(all(F(l,MARKOV_M)<=v<=F(h,MARKOV_M) for l,v,h in zip(wl,exact,wh)),'Markov sandwich failure')
        masks={}
        for k in (0,10,50):
            old=[j for j,l in enumerate(wl) if l>=k*UNIT*MARKOV_M]
            true=[j for j,v in enumerate(exact) if v>=k*UNIT]
            require(set(old)<=set(true),'historical mask not contained in exact release')
            require(len(old)==d['by_kmin'][str(k)]['kept_windows'],'old release count mismatch')
            ar=d['artifacts'].get(f'win32_k{k}')
            if ar is not None:require([tuple(p) for p in ar['patterns']]==[bw[j] for j in old],'old release mask mismatch')
            masks[str(k)]=dict(historical=old,exact=true)
        km=max(t['ks']);keep=masks[str(km)]['historical']
        require(all(set(keep)<=set(masks[str(k)]['historical']) and set(keep)<=set(masks[str(k)]['exact']) for k in t['ks']),'release nesting failed')
        art=d['artifacts'][f'win32_k{km}'];patterns=[bw[j] for j in keep]
        lo=[F(wl[j],MARKOV_M) for j in keep];hi=[F(wh[j],MARKOV_M) for j in keep]
    require(art and art['delta_x']==art['delta_q']==0 and art.get('delta_t',art.get('delta_w'))==0 and art['ue_eps'] is None,'not frozen zero-noise D1')
    require(art['gamma_max_int']==art['gamma_min_int']==0 and int(art['scale'])>0,'unexpected old multiplier')
    return patterns,lo,hi,art,masks,flows,incoming

def reduced_data(W):
    n,z,g,*_=W
    cb=cost_bounds(n,list(map(int,z['x'])))
    require(cb is not None,'unsupported BPR exponent')
    gap=global_gap(n,z['q'],list(map(int,z['x'])),limit=F(1,1000000),cb=cb)
    lo,hi=cb
    E=int(gap['tstt_hi'])-int(gap['sptt_lo'])
    require(E>=0,'negative excess budget')
    rows=[]
    for k,o0 in enumerate(n.origins):
        o=int(o0);es=allowed(n,o,z['x'])
        adj=adjacency(n,allowed(n,o))
        dl=dijkstra(adj,o,lo);dh=dijkstra(adj,o,hi)
        raw=set(map(int,z['ee'][z['oo']==k]))
        outside=[e for e in es if e not in raw and dl[int(n.u[e])] is not None]
        v=[max(0,lo[e]+dl[int(n.u[e])]-dh[int(n.v[e])]) for e in outside]
        rows.append((es,min(v) if v else None,len(v)))
    return gap,E,rows

def fast_bound(W,t,S,rd):
    n,z,g,_,_,_,_,Q,w,*_=W
    pats,lo,hi,art,*_=S
    gap,E,rows=rd
    a,b=t['a'],t['b'];scale=int(art['scale']);parts=[]
    for sign,s in [(1,'max'),(-1,'min')]:
        lam=list(map(int,art[f'lam_{s}_int']));require(len(lam)==n.m,'link dual dimension')
        if t['mode']=='ANON_TURN':
            triples=art[f'tau_{s}'];m={(int(e1),int(e2)):int(v) for e1,e2,v in triples}
            require(len(m)==len(triples) and set(m)<=set(pats),'turn dual support')
            mu=[m.get(p,0) for p in pats]
            sc,dp=exact_anon_turn_dp(g,set(pats),a,b,sign,lam,m,scale)
        else:
            mu=list(map(int,art[f'mu_{s}_int']));require(len(mu)==len(pats),'window dual dimension')
            sc,dp=exact_window_dp(g,a,b,pats,sign,lam,mu,scale)
        require(sc.keys()==w.keys(),'old OD score coverage')
        raw=F(sum(int(x)*l for x,l in zip(z['x'],lam))+sum(int(w[i])*int(sc[i]) for i in w))
        raw+=sum(v*(h if v>=0 else l) for v,l,h in zip(mu,lo,hi))
        # Max sensor reward on a transition that ends with edge e.
        # Every positive-reward suffix is a suffix of the longest hit.
        end_reward=defaultdict(int)
        if t['mode']=='ANON_TURN':
            for p,v in zip(pats,mu):end_reward[p[-1]]=max(end_reward[p[-1]],-v)
        else:
            for p in pats:
                rew=sum(max(0,-v) for u,v in zip(pats,mu) if len(u)<=len(p) and p[-len(u):]==u)
                end_reward[p[-1]]=max(end_reward[p[-1]],rew)
        edge_reward=[-lam[e]+end_reward[e] for e in range(n.m)]
        rho=F(0);possible=True
        for k,(es,r,num) in enumerate(rows):
            if num==0:continue
            scores=[v for (i,d),v in sc.items() if i==k]
            if not scores:continue
            # On a simple path each edge/turn/window occurs at most once.
            # A simple path leaves each vertex at most once; optimize its
            # per-vertex outgoing reward, also bounding coincident window hits.
            by_vertex=defaultdict(int)
            for e in es:
                u=int(n.u[e]);by_vertex[u]=max(by_vertex[u],edge_reward[e])
            H=max(0,sign*scale)+sum(by_vertex.values())
            diff=max(0,H-min(scores))
            if diff==0:continue
            if not r:possible=False;break
            rho=max(rho,F(diff,r))
        parts.append(dict(sign=sign,old_side=rat(raw/scale),rho=rat(rho) if possible else None,
                          extension_side=rat((raw+rho*E)/scale) if possible else None,dp=dp))
    old=F(100,Q)*sum((unrat(p['old_side']) for p in parts),F(0))
    require(old>=0 and min(F(100),old)==unrat(t['old_upper']),'archived exact DAG upper mismatch')
    U=F(100)
    if all(p['extension_side'] is not None for p in parts):
        U=F(100,Q)*sum((unrat(p['extension_side']) for p in parts),F(0))
        require(U>=old,'extension below old bound')
    return min(F(100),U),dict(sides=parts,old_replay_pp=rat(old),excess_budget=str(E),gap=gap,
                               outside_arcs=sum(r[2] for r in rows),zero_reduced_origins=sum(r[1]==0 for r in rows))

class WindowMachine:
    """Exact prefix/suffix machine; output IDs include overlapping windows."""
    def __init__(self,pats):
        self.prefix=sorted({()}|{p[:j] for p in pats for j in range(1,len(p))})
        self.idx={p:i for i,p in enumerate(self.prefix)};self.pats=pats;self.cache={}
    def step(self,s,e):
        key=s,e
        if key not in self.cache:
            v=self.prefix[s]+(e,)
            hits=tuple(i for i,p in enumerate(self.pats) if len(v)>=len(p) and v[-len(p):]==p)
            nxt=next(self.idx[v[-j:]] for j in range(len(v),0,-1) if v[-j:] in self.idx) if any(v[-j:] in self.idx for j in range(1,len(v)+1)) else 0
            self.cache[key]=(nxt,hits)
        return self.cache[key]

def full_outer(W,t,S,cap):
    """All reachable full-graph states, no truncation allowed for a certificate.
    Equalities use exact rational reference sensor counts. Cycles allowed => outer.
    """
    n,z,g,_,_,_,_,Q,*_=W
    q,x=z['q'],z['x'];pats,lo,hi,_,_,flows,incoming=S
    mode=t['mode'];a,b=t['a'],t['b']
    rows=[];rhs=[];ri={};cols=[];risk=[];kinds=[]
    def rid(key,v):
        if key not in ri:
            if len(rows)>=cap:raise CapacityLimit('rows')
            ri[key]=len(rows);rows.append(key);rhs.append(v)
        else:require(rhs[ri[key]]==v,'RHS mismatch')
        return ri[key]
    def add(col,r,kind):
        if len(cols)>=cap:raise CapacityLimit('columns')
        cols.append(col);risk.append(r);kinds.append(kind)
    for e in np.flatnonzero(x>0):rid(('link',int(e)),int(x[e]))
    for i,p in enumerate(pats):
        v=pattern_value(n,z,p,flows,incoming)
        require(lo[i]<=v<=hi[i],'sensor exact RHS outside Markov interval')
        rid(('sensor',i),v)
    turn={p:i for i,p in enumerate(pats)} if mode=='ANON_TURN' else None
    machine=WindowMachine(pats) if turn is None else None
    for k,o0 in enumerate(n.origins):
        o=int(o0);terms=set(map(int,np.flatnonzero(q[o]>0)))
        if not terms:continue
        es=allowed(n,o,x);adj=adjacency(n,es)
        for d in sorted(terms):rid(('od',k,d),int(q[o,d]))
        start=(o,-1 if turn is not None else 0,0);dem=sum(map(int,q[o]))
        def state(s):return rid(('state',k,*s),dem if s==start else 0)
        queue=deque([start]);seen={start};state(start)
        while queue:
            u,s,bm=queue.popleft();cur=(u,s,bm);i=state(cur)
            if u in terms:add([(i,1),(ri['od',k,u],1)],int(bm==3),'exit')
            for v,e in adj[u]:
                if turn is not None:
                    if s!=-1 and (s,e) not in turn:continue
                    nxt=e;hits=() if s==-1 else (turn[s,e],)
                else:nxt,hits=machine.step(s,e)
                ns=(v,nxt,bm|(1 if e==a else 0)|(2 if e==b else 0));j=state(ns)
                if ns not in seen:seen.add(ns);queue.append(ns)
                add([(i,1),(j,-1),(ri['link',e],1)]+[(ri['sensor',h],1) for h in hits],0,'arc')
    return build(rows,rhs,cols,risk,kinds)

def fallback(W,t,S,cap,seconds,replay=None):
    Q=W[7];mass=dict(arc=sum(map(int,W[1]['x'])),exit=Q)
    try:P=full_outer(W,t,S,cap)
    except CapacityLimit as e:return F(100),dict(status='capacity_limit',reason=str(e),dual=None)
    if replay is None:
        U,sides,dual=upper_pair(P,Q,mass,seconds)
    else:
        dual=replay;require([d['sign'] for d in dual]==[1,-1],'missing paired sides')
        sides=None;U=min(F(100),sum((exact_side(P,Q,mass,d['sign'],d['y'],d['scale'])[0] for d in dual),F(0)))
    require(U>=0,'negative outer width')
    if dual:
        chk=min(F(100),sum((exact_side(P,Q,mass,d['sign'],d['y'],d['scale'])[0] for d in dual),F(0)))
        require(chk==U,'outer exact replay mismatch')
    return U,dict(status='certified_bound' if dual else 'lp_unresolved',rows=len(P['rows']),columns=len(P['columns']),dual=dual,sides=sides)


def priced_full(W,t,S,rd,work_cap=12000000):
    """Exact Lagrangian upper on complete full-network product-state walks.
    A label-correcting max heap may fail to converge (e.g. positive cycle).
    No bound is emitted unless the whole reachable state graph is covered and
    all integer transition inequalities are independently checked.
    """
    from heapq import heappop,heappush
    n,z,g,_,_,_,_,Q,w,*_=W
    pats,lo,hi,art,*_=S;gap,E,_=rd
    if not E or unrat(gap['gap_upper'])>F(1,100000000):
        return F(100),dict(status='not_attempted_large_gap')
    scale=int(art['scale']);G=10**6
    slack=THRESH-unrat(t['old_upper'])
    if slack<=0:return F(100),dict(status='not_attempted_no_slack')
    gi=int(slack*Q*scale*G*F(9,20)/(100*E))
    if gi<=0:return F(100),dict(status='not_attempted_zero_price')
    cb=cost_bounds(n,list(map(int,z['x'])));cl,ch=cb
    q,x=z['q'],z['x'];a,b=t['a'],t['b'];results=[]
    for sign,side in ((1,'max'),(-1,'min')):
        lam=list(map(int,art[f'lam_{side}_int']))
        if t['mode']=='ANON_TURN':
            idx={p:i for i,p in enumerate(pats)}
            md={(int(e1),int(e2)):int(v) for e1,e2,v in art[f'tau_{side}']}
            mu=[md.get(p,0) for p in pats];wm=None
        else:
            idx=None;mu=list(map(int,art[f'mu_{side}_int']));wm=WindowMachine(pats)
        count=0;total_scores=0;states=0
        for k,o0 in enumerate(n.origins):
            o=int(o0);terms=list(map(int,np.flatnonzero(q[o]>0)))
            if not terms:continue
            es=allowed(n,o,x);adj=adjacency(n,es)
            shortest=adjacency(n,allowed(n,o))
            dl=dijkstra(shortest,o,cl);dh=dijkstra(shortest,o,ch)
            red={e:max(0,cl[e]+dl[int(n.u[e])]-dh[int(n.v[e])])
                 for e in es if dl[int(n.u[e])] is not None}
            ec={e:-lam[e]*G-gi*r for e,r in red.items()}
            def arcs(st):
                u,s,bm=st
                for v,e in adj[u]:
                    if idx is not None:
                        if s!=-1 and (s,e) not in idx:continue
                        nxt=e;pen=0 if s==-1 else mu[idx[s,e]]
                    else:
                        nxt,h=wm.step(s,e);pen=sum(mu[j] for j in h)
                    ns=(v,nxt,bm|(1 if e==a else 0)|(2 if e==b else 0))
                    yield ns,ec[e]-pen*G
            start=(o,-1 if idx is not None else 0,0)
            labels={start:0};heap=[(0,start)]
            while heap:
                neg,st=heappop(heap);val=-neg
                if labels[st]!=val:continue
                for ns,rew in arcs(st):
                    count+=1
                    if count>work_cap:return F(100),dict(status='work_cap',price=rat(F(gi,G)),side=side)
                    cand=val+rew
                    if ns not in labels or cand>labels[ns]:
                        labels[ns]=cand;heappush(heap,(-cand,ns))
            # Independent pointwise inequality (coverage includes every legal reachable walk).
            require(labels[start]==0,'unexpected start improvement')
            scores={}
            for st,value in labels.items():
                u,s,bm=st
                if u in terms:
                    val=value+sign*scale*G*int(bm==3)
                    scores[u]=max(scores.get(u,val),val)
                for ns,rew in arcs(st):
                    require(ns in labels and labels[ns]>=value+rew,'priced graph incomplete or positive residual')
            require(set(scores)==set(terms),'priced OD scores incomplete')
            total_scores+=sum(int(q[o,d])*scores[d] for d in terms);states+=len(labels)
        raw=G*(sum(int(v)*l for v,l in zip(x,lam))+sum(v*(h if v>=0 else l) for v,l,h in zip(mu,lo,hi)))+total_scores+gi*E
        results.append(dict(sign=sign,side=rat(F(raw,scale*G)),relaxations=count,states=states))
    U=F(100,Q)*sum((unrat(d['side']) for d in results),F(0))
    require(U>=0,'negative priced bound')
    return min(F(100),U),dict(status='certified_bound',price=rat(F(gi,G)),sides=results)
