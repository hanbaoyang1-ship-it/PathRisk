"""Exact pointwise certificate verification on a finite origin DAG, without enumerating paths."""
from collections import defaultdict,deque
import time
import numpy as np
from model import npz
from traffic_core import Network,require

class Automaton:
    def __init__(self,patterns):
        self.child=[{}];self.fail=[0];self.reward=[0];self.cache={}
        for pat,coef in patterns:
            s=0
            for e in pat:
                if e not in self.child[s]:
                    self.child[s][e]=len(self.child);self.child.append({});self.fail.append(0);self.reward.append(0)
                s=self.child[s][e]
            self.reward[s]+=int(coef)
        q=deque(self.child[0].values())
        while q:
            s=q.popleft()
            for e,v in self.child[s].items():
                f=self.fail[s]
                while f and e not in self.child[f]:f=self.fail[f]
                self.fail[v]=self.child[f].get(e,0)
                self.reward[v]+=self.reward[self.fail[v]]
                q.append(v)
    def step(self,s,e):
        k=(s,e)
        if k not in self.cache:
            while s and e not in self.child[s]:s=self.fail[s]
            v=self.child[s].get(e,0);self.cache[k]=(v,self.reward[v])
        return self.cache[k]

class Graph:
    """The full comparison support uses ALL frozen DAG arcs on positive-count
    links. Removing zero-count links cannot remove a positive feasible path.
    Positive OD destinations may terminate and also continue if DAG permits.
    """
    def __init__(self,n,z,ref,mod,slack):
        self.n=n;self.z=z;self.groups={m:[] for m in ('expanded','full')}
        self.poslinks=set(int(label[1]) for label,b in zip(mod.labels,mod.b) if len(label)==2 and label[0]==0 and b>0)
        rawtotal=0
        cost=n.costs(z['x'])
        for k,o0 in enumerate(n.origins):
            o=int(o0);d=z['distance_labels'][k];ed=z['arc_edges'][z['arc_origins']==k].astype(int)
            require(len(ed)==len(set(ed.tolist())),"duplicate DAG edge")
            require(np.all(d[n.v[ed]]>d[n.u[ed]]) and np.all((n.u[ed]>=n.first-1)|(n.u[ed]==o)) and np.all(n.v[ed]!=o),"illegal DAG")
            term=set(map(int,np.flatnonzero(z['q'][o]>0)))
            require(o not in term,"self OD unsupported")
            order=list(map(int,np.argsort(d)))
            sel=ed[(d[n.u[ed]]+cost[ed]-d[n.v[ed]]<=slack)|(ref['edge_flow'][k,ed]>0)]
            def construct(es):
                adj=defaultdict(list)
                for e in es:adj[int(n.u[e])].append((int(e),int(n.v[e])))
                count=[0]*n.n
                for v in reversed(order):count[v]=int(v in term)+sum(count[w] for _,w in adj[v])
                # Only routes ending at a positive OD destination.
                adj={u:[(e,v) for e,v in l if count[v]>0] for u,l in adj.items() if count[u]>0}
                return (k,o,term,order,adj,int(count[o]))
            rawtotal+=construct(ed)[-1]
            for name,es in [('expanded',sel),('full',ed)]:
                row=construct([int(e) for e in es if int(e) in self.poslinks])
                require(row[-1]>0,"origin lost all positive-count routes")
                self.groups[name].append(row)
        self.counts={name:sum(x[-1] for x in rows) for name,rows in self.groups.items()}
        self.raw_full=rawtotal
        require(rawtotal==mod.audit['full_original_DAG_routes'],"raw DAG count mismatch")
        require(self.counts['full']>=self.counts['expanded'],"support not nested")

    @classmethod
    def load(cls,data,stage3,net,mod,slack):
        n=Network(data,net);z=npz(stage3/'observation.npz');ref=npz(stage3/'reference_continuation_markov.npz')
        return cls(n,z,ref,mod,slack)

    def check(self,cert,a,b,mode,cap=3000000,termcap=128,batch=0):
        """DP over (node, AC state, seen-target bitmask).
        All scores are exact Python ints; min/max retain witness routes.
        Counts are computed independently from the unweighted DAG.
        """
        st=time.monotonic()
        edge={};od={};patterns=[]
        for label,val in cert['terms']:
            if label[0]=='link':edge[int(label[1])]=int(val)
            elif label[0]=='od':od[int(label[1]),int(label[2])]=int(val)
            elif label[0]=='window':patterns.append((tuple(map(int,label[1:])),int(val)))
            else:raise ValueError('unknown term label')
        if len(patterns)>termcap:return dict(status='term_cap',routes=self.counts[mode],seconds=time.monotonic()-st)
        ac=Automaton(patterns);den=int(cert['den'])
        global_min=None;global_max=None;states=0;transitions=0;lo_w=None;hi_w=None;pool=[]
        for k,o,term,order,adj,count in self.groups[mode]:
            tab={o:{(0,0):(0,0,(),())}}
            local_min=None;local_max=None;local_lo=None;local_hi=None
            for u in order:
                cur=tab.pop(u,None)
                if not cur:continue
                states+=len(cur)
                if states>cap:return dict(status='state_cap',routes=self.counts[mode],states=states,seconds=time.monotonic()-st)
                for (s,mask),(lo,hi,lp,hp) in cur.items():
                    if u in term:
                        off=od.get((k,u),0)-den*int(mask==3)
                        if batch and (local_min is None or lo+off<local_min):local_min=lo+off;local_lo=[k,list(lp)]
                        if batch and (local_max is None or hi+off>local_max):local_max=hi+off;local_hi=[k,list(hp)]
                        if global_min is None or lo+off<global_min:global_min=lo+off;lo_w=[k,list(lp)]
                        if global_max is None or hi+off>global_max:global_max=hi+off;hi_w=[k,list(hp)]
                    for e,v in adj.get(u,[]):
                        transitions+=1
                        ns,reward=ac.step(s,e);nm=mask|(1 if e==a else 0)|(2 if e==b else 0)
                        delta=edge.get(e,0)+reward
                        target=tab.setdefault(v,{})
                        key=(ns,nm);old=target.get(key)
                        if old is None:target[key]=(lo+delta,hi+delta,lp+(e,),hp+(e,))
                        else:
                            ol,oh,olp,ohp=old
                            target[key]=(lo+delta if lo+delta<ol else ol,hi+delta if hi+delta>oh else oh,
                                         lp+(e,) if lo+delta<ol else olp,hp+(e,) if hi+delta>oh else ohp)
            require(not tab,"topological processing incomplete")
            if batch:
                if local_min:pool.append((local_min,local_lo))
                if local_max:pool.append((local_max,local_hi))
        require(global_min is not None,"empty DAG")
        result=dict(status='exact_zero' if global_min==global_max==0 else 'counterexample',
                    routes=self.counts[mode],minimum=int(global_min),maximum=int(global_max),
                    states=states,transitions=transitions,automaton_states=len(ac.child),seconds=time.monotonic()-st)
        if global_min!=0:result['min_path']=lo_w
        if global_max!=0:result['max_path']=hi_w
        for field,score in [('min_path',global_min),('max_path',global_max)]:
            if field in result:
                k,p=result[field];require(self.path_score(cert,a,b,k,p)==score,"DP witness mismatch")
        if batch and result['status']=='counterexample':
            # Always include global extreme witnesses, then other origin extrema.
            # Prefer distinct origins for diverse counterexamples, deterministic ties.
            pool.sort(key=lambda x:(-abs(x[0]),x[1][0],x[1][1]))
            chosen=[];seen=set();origins=set()
            def put(score,w):
                key=(w[0],tuple(w[1]))
                if score and key not in seen and len(chosen)<batch:
                    require(self.path_score(cert,a,b,*w)==score,"batch witness mismatch")
                    chosen.append(w);seen.add(key);origins.add(w[0])
            if global_min:put(global_min,lo_w)
            if global_max:put(global_max,hi_w)
            for score,w in pool:
                if w[0] not in origins:put(score,w)
            for score,w in pool:put(score,w)
            result['batch_paths']=chosen
        return result

    def path_score(self,cert,a,b,k,p):
        val=-int(cert['den'])*int(a in p and b in p)
        dest=int(self.n.v[p[-1]])
        for label,w in cert['terms']:
            if label[0]=='link':val+=int(w)*int(label[1] in p)
            elif label[0]=='od':val+=int(w)*int(label[1]==k and label[2]==dest)
            else:
                pat=tuple(label[1:]);val+=int(w)*sum(tuple(p[i:i+len(pat)])==pat for i in range(len(p)-len(pat)+1))
        return val
