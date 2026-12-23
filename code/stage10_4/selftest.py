"""Deterministic independent finite toy oracles and adversarial regressions."""
from contextlib import contextmanager
from pathlib import Path
from fractions import Fraction as F
from types import SimpleNamespace
import tempfile
import numpy as np
from traffic_core import Network,require
from risk_lp import dag_arcs
from precision import UNIT,audit,full_graph,rat,unrat
from od_certificate import od_weights
from stage9d_core import dimensionless_price_info
from geometry import global_gap,shortest_support,power_bounds
from expanded import expanded_audit,simple_pool,outer,exact_side
from noise_audit import audit_cell

@contextmanager
def fixture(kind):
    if kind=='merge':
        edges=[(0,2),(2,4),(0,3),(3,4),(4,5),(5,6),(6,7),(7,8),(8,9),(9,10),(10,1),(9,11),(11,1)]
        P=[(i,i+1,4,5,6,7,8,j,j+1) for i in (0,2) for j in (9,11)]
        flows=[25]*4;a,b=0,9
    else:
        edges=[(0,2),(2,3),(3,4),(4,1)];P=[tuple(range(4))];flows=[100];a,b=0,3
    with tempfile.TemporaryDirectory() as tmp:
        d=Path(tmp)/'SiouxFalls';d.mkdir()
        N=max(max(e) for e in edges)+1
        net=f'<NUMBER OF ZONES> 2\n<NUMBER OF NODES> {N}\n<FIRST THRU NODE> 1\n<NUMBER OF LINKS> {len(edges)}\n<END OF METADATA>\n'
        net+=''.join(f'{u+1} {v+1} 100 1 1 0.15 4 1 0 1 ;\n' for u,v in edges)
        (d/'toy_net.tntp').write_text(net,encoding='utf8')
        (d/'toy_trips.tntp').write_text('<NUMBER OF ZONES> 2\n<TOTAL OD FLOW> 100\n<END OF METADATA>\nOrigin 1\n2 : 100;\n',encoding='utf8')
        n=Network(tmp,'SiouxFalls')
        x=np.array([sum(f*UNIT for p,f in zip(P,flows) if e in p) for e in range(n.m)],dtype=np.int64)
        q=np.rint(n.qoff*UNIT).astype(np.int64)
        oo,ee,dist=dag_arcs(n,x/UNIT,n.costs(x/UNIT));w=x[ee].copy()
        require(np.array_equal(audit(n,q,oo,ee,dist,w),x),'toy snapshot')
        z=dict(q=q,x=x,oo=oo,ee=ee,d=dist,w=w);g=full_graph(n,q,oo,ee,dist,x)
        c,sh,S,cbar=dimensionless_price_info(n,g,q,x)
        rp=[(0,p,f*UNIT) for p,f in zip(P,flows)]
        yield (n,z,g,c,sh,S,cbar,int(q.sum()),od_weights(n,q),rp,[set(range(n.m))],{}),P,a,b

def run():
    with fixture('merge') as (W,P,a,b):
        n,z,g,*_=W
        require(shortest_support(W)['coverage'],'known full shortest support')
        gap=global_gap(n,z['q'],list(map(int,z['x'])))
        require(gap['status']=='certified_pass' and gap['upper']<1e-9,'known exact UE')
        print('[PASS] exact symmetric Wardrop gap and support',flush=True)
        r=expanded_audit(W,a,b,15,100,1000)
        require(r['status']=='certified_open_full_simple' and unrat(r['exact_lower_pp'])==50 and unrat(r['cert_upper_pp'])==50,'50pp analytic width oracle')
        print('[PASS] full-path lower and exact outer upper = 50pp',flush=True)
        _,complete,_=simple_pool(n,z,W[9],1,1)
        require(not complete,'truncated enumeration marked complete')
        print('[PASS] truncated enumeration cannot supply full upper',flush=True)
        # Alter DAG only; all physical shortest paths stay intact.
        group=g.groups['full'][0]
        adj={u:[(e,v) for e,v in vals if e!=a] for u,vals in group[4].items()}
        fake=SimpleNamespace(groups={'full':[(group[0],group[1],group[2],group[3],adj,group[5])]})
        require(not shortest_support((n,z,fake))['coverage'],'omitted shortest link undetected')
        print('[PASS] missing shortest support detected conservatively',flush=True)
        # Feasible but highly non-equilibrium by construction.
        x=[0]*n.m
        for e in P[0]:x[e]=100*UNIT
        require(global_gap(n,z['q'],x)['status']=='certified_fail','suboptimal feasible flow not detected')
        lo,hi=power_bounds(F(1,4),F(1,2))
        require(lo<=F(1,2)<=hi and hi-lo<F(1,10**50),'noninteger power lower-side enclosure')
        lo,hi=power_bounds(F(4),F(1,2))
        require(lo<=F(2)<=hi and hi-lo<F(1,10**50),'noninteger power upper-side enclosure')
        n.p[0]=3.5
        require(global_gap(n,z['q'],x)['status']=='certified_fail','noninteger exponent gap')
        n.p[0]=33
        require(global_gap(n,z['q'],x)['status']=='unsupported_BPR_exponent','unsupported exponent not fail-closed')
        n.p[0]=4
        print('[PASS] actual BPR gap failure and unsupported exponent',flush=True)
        w1=[[0,list(p),rat(F(v*UNIT))] for p,v in zip(P,(25,-25,-25,25))]
        w2=[[0,list(p),rat(F(v*UNIT))] for p,v in zip(P,(-25,25,25,-25))]
        c=dict(a=a,b=b,mode='od_link',patterns=[],proof_kind='path_R0',
               proof=dict(exact_lower_pp=rat(F(50)),artifact=dict(max_witness=w1,min_witness=w2)),
               proof_source='toy',proof_source_sha256='toy',
               regimes={'R2_1pct_UE':dict(delta_x=.01,delta_q=0,delta_sensor=.01,ue_eps=.0001)})
        rows=audit_cell(W,c)
        require(rows[0]['status']=='certified_open_actual_gap' and unrat(rows[0]['certified_lower_pp'])==50,'actual-gap witness oracle')
        print('[PASS] exact archived witness replay under actual BPR',flush=True)
    with fixture('chain') as (W,P,a,b):
        r=expanded_audit(W,a,b,15,100,1000)
        require(r['status']=='certified_closed_full_simple' and unrat(r['cert_upper_pp'])==0,'unique path closure oracle')
        print('[PASS] unique-path closed upper = 0',flush=True)
    print('[SELFTEST PASS] 7 regression checks',flush=True)
