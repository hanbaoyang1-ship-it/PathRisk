"""Re-evaluate archived exact witnesses at THEIR actual BPR costs, no LP."""
from collections import defaultdict
from fractions import Fraction as F
import numpy as np
from precision import rat,unrat
from traffic_core import require
from primal_witness import verify_exact_rational_witness_od_link
from geometry import global_gap
from legacy_lower import make_problem,exact_check,MARKOV_M,exact_markov_turns_and_windows

THRESH=F(1,100000)

def pattern_value(n,z,p,flows,incoming):
    # True rational reference Markov pattern count, unquantized within UNIT.
    ans=F(0)
    for k,f in enumerate(flows):
        a=f.get(p[0],0)
        if not a:continue
        val=F(a)
        for e0,e in zip(p,p[1:]):
            b=f.get(e,0)
            if not b:val=F(0);break
            den=incoming[k][int(n.v[e0])]
            require(den>0,"positive Markov transition without incoming flow")
            val*=F(b,den)
        ans+=val
    return ans

def audit_cell(W,c):
    n,z,g,cdim,_,S,_,Q,_,rp,dsets,_=W
    a,b,mode=c['a'],c['b'],c['mode'];p=c['proof'];kind=c['proof_kind']
    width=unrat(p['exact_lower_pp']);require(width>THRESH,"archived lower not open")
    patterns=c['patterns'];x=list(map(int,z['x']))
    deltas=[]
    if kind=='path_R0':
        require(mode=='od_link',"wrong mode for OD/link path proof")
        verify_exact_rational_witness_od_link(n,rp,Q,a,b,p['artifact'],p['exact_lower_pp'],
                      dag_edge_sets=dsets,q_int=z['q'],x_int=z['x'])
        for name in ('max_witness','min_witness'):
            sums=defaultdict(F)
            for k,path,val in p['artifact'][name]:
                for e in path:sums['link',e]+=unrat(val)
            require(all(v==0 for v in sums.values()),"path proof link mismatch")
            deltas.append(sums)
    else:
        require(kind in ('product_R0','product_R2'),"unknown proof kind")
        problem=make_problem(n,z,a,b,mode,patterns,noise=kind=='product_R2')
        gains=[];cmap={col[0]:col for col in problem.cols}
        for name in ('positive_witness','negative_witness'):
            wit=p[name];gains.append(exact_check(problem,wit))
            sums=defaultdict(F)
            for key,val in wit:
                for k,coef in cmap[tuple(key)][2]:
                    if k[0] in ('link','turn','win','od'):sums[k]+=coef*unrat(val)
            require(all(v==0 for k,v in sums.items() if k[0]=='od'),"changed fixed OD")
            deltas.append(sums)
        require(gains[0]-gains[1]==width,"replayed risk width mismatch")
    # Calculate EXACT reference sensor counts for changed sensors only. This
    # avoids treating the prior outward-rounded noise interval as exact.
    flows=[{} for _ in range(n.nr)];incoming=[defaultdict(int) for _ in range(n.nr)]
    for k,e,f in zip(z['oo'],z['ee'],z['w']):
        k,e,f=int(k),int(e),int(f)
        if f>0:flows[k][e]=f;incoming[k][int(n.v[e])]+=f
    keys={k for ds in deltas for k,v in ds.items() if v and k[0] in ('turn','win')}
    sensor={k:pattern_value(n,z,tuple(k[1:]) if k[0]=='turn' else patterns[k[1]],flows,incoming) for k in keys}
    gaps=[];metrics=[]
    cache={}
    for ds in deltas:
        xp=tuple(F(v)+ds.get(('link',e),F(0)) for e,v in enumerate(x))
        require(all(v>=0 for v in xp),"negative aggregate world")
        if xp not in cache:cache[xp]=global_gap(n,z['q'],xp)
        gaps.append(cache[xp])
        link_ratio=F(0);sensor_ratio=F(0);zero_violation=False
        for k,v in ds.items():
            if not v:continue
            if k[0]=='link':
                ref=x[k[1]]
                if not ref:zero_violation=True
                else:link_ratio=max(link_ratio,abs(v)/ref)
            if k[0] in ('turn','win'):
                ref=sensor[k]
                if not ref:zero_violation=True
                else:sensor_ratio=max(sensor_ratio,abs(v)/ref)
        metrics.append(dict(link_ratio=rat(link_ratio),sensor_ratio=rat(sensor_ratio),zero_violation=zero_violation,
                            changed_links=sum(1 for k,v in ds.items() if k[0]=='link' and v),
                            changed_sensors=sum(1 for k,v in ds.items() if k[0] in ('turn','win') and v)))
    results=[]
    for regime,settings in c['regimes'].items():
        require(F(str(settings['ue_eps']))==F(1,10000),"unexpected equilibrium threshold")
        require(F(str(settings['delta_q']))>=0,"invalid OD noise")
        dx,ds=F(str(settings['delta_x'])),F(str(settings['delta_sensor']))
        strict=all(not m['zero_violation'] and unrat(m['link_ratio'])<=dx and unrat(m['sensor_ratio'])<=ds for m in metrics)
        if not strict:status='unresolved_strict_noise'
        elif all(z0['status']=='certified_pass' for z0 in gaps):status='certified_open_actual_gap'
        elif any(z0['status']=='certified_fail' for z0 in gaps):status='old_witness_actual_gap_failed'
        else:status='unresolved_actual_gap'
        results.append(dict(regime=regime,status=status,settings=settings,proof_kind=kind,
                    source=c['proof_source'],source_sha256=c['proof_source_sha256'],
                    old_lower_pp=rat(width),certified_lower_pp=rat(width) if status=='certified_open_actual_gap' else rat(F(0)),
                    strict_noise_pass=strict,deviation=metrics,actual_gaps=gaps,od_unchanged=True,
                    scope="existence replay only; failed old witness is not a closure proof"))
    return results
