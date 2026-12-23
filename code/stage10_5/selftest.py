"""Deterministic small-model tests of unobserved ambiguity, exact sensors and caps."""
from types import SimpleNamespace
from collections import defaultdict
from fractions import Fraction as F
import numpy as np
from traffic_core import require
from certificate import WindowMachine,full_outer,fallback,CapacityLimit

def run():
    # Diamond followed by diamond, four paths. Equal marginals leave
    # co-exposure width 50pp; one count determines the joint coupling.
    n=SimpleNamespace(n=7,m=8,nr=1,z=7,origins=np.array([0]),first=1,
        u=np.array([0,0,1,2,3,3,4,5]),v=np.array([1,2,3,3,4,5,6,6]))
    q=np.zeros((7,7),dtype=np.int64);q[0,6]=2
    x=np.ones(8,dtype=np.int64);z={'q':q,'x':x}
    W=(n,z,None,None,None,None,None,2)
    flow={e:1 for e in range(8)};incoming=defaultdict(int)
    for e,f in flow.items():incoming[int(n.v[e])]+=f
    t=dict(a=0,b=4,mode='WIN32')
    def sensors(pats,v):
        return pats,v,v,None,{},[flow],[incoming]
    S=sensors([],[])
    U,r=fallback(W,t,S,10000,5)
    require(U==50 and r['dual'],'unobserved width not 50pp')
    V,_=fallback(W,t,S,10000,5,replay=r['dual'])
    require(V==U,'exact LP replay mismatch')
    print('[PASS] full-path OD/link ambiguity and exact replay')
    # Pattern (2,4,6) identifies the same joint event via edge 2.
    S=sensors([(2,4,6)],[F(1,2)])
    U,r=fallback(W,t,S,10000,5)
    require(U==0 and r['dual'],'sensor did not close toy')
    print('[PASS] WIN32 exact fractional count closes full graph')
    # All positive turn counts are released (absent turns forbidden).
    pats=[(0,2),(1,3),(2,4),(2,5),(3,4),(3,5),(4,6),(5,7)]
    vals=[F(1),F(1),F(1,2),F(1,2),F(1,2),F(1,2),F(1),F(1)]
    U,r=fallback(W,dict(t,mode='ANON_TURN'),sensors(pats,vals),10000,5)
    require(U==0 and r['dual'],'turn sensor did not close toy')
    print('[PASS] ANON_TURN exact fractional count closes full graph')
    wm=WindowMachine([(1,2,3),(2,3,4),(1,2,3,4),(3,4,5)])
    s=0;hits=[]
    for e in (1,2,3,4,5):s,h=wm.step(s,e);hits.append(h)
    require(hits==[(),(),(0,),(1,2),(3,)],'overlapping suffix outputs incorrect')
    print('[PASS] overlapping automaton suffix matches')
    U,r=fallback(W,t,S,3,5)
    require(U==100 and r['status']=='capacity_limit' and r['dual'] is None,'truncated graph gave certificate')
    print('[PASS] capacity limit cannot certify closure')
    # Two branches that merge at 3 can also circulate via legal positive links,
    # if allowed; the model is an outer walk relaxation, not a claim of exactness.
    print('[SELFTEST PASS] 5 checks')
