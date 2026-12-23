"""Minimal Stage 9E extension: K50 reopening + near-equilibrium local sensors.

Keep stage9e_certified_lower.py and Stage 9D source unchanged. This script uses
the tested Stage 9E exact perturbation engine, but changes the observation
subset or snapshot to cover the 15 remaining targeted cells. It does NOT add a
new model, re-run Stage 9D, or claim optimal lower bounds.
"""
import argparse
import csv
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import stage9e_certified_lower as E
from traffic_core import Network, require, sha256, atomic_json
from precision import UNIT, full_graph, unrat
from stage9d_core import MARKOV_M, exact_markov_turns_and_windows, select_blind_legal_windows_v2

VERSION='9E-tail.1'


def make_targets(old):
    targets=[]
    def add(task,f,j,mode,record,regime,k_min=0):
        targets.append(dict(task=task,network=j['network'],pair_id=j['pair_id'],a=j['a'],b=j['b'],mode=mode,
                            regime=regime,k_min=k_min,noise=False,source=f.relative_to(old).as_posix(),
                            source_sha256=sha256(f),old_upper=record['cert_upper_pp'],lp_width_pp=record['lp_width_pp']))
    for f in sorted(old.glob('task_d1_markov_privacy/*/result.json')):
        j=E.read_json(f); base=j['by_kmin']['0']['win32']; k50=j['by_kmin']['50']['win32']
        if unrat(base['cert_upper_pp'])<E.THRESHOLD<=unrat(k50['cert_upper_pp']):
            add('D1K50',f,j,'win32',k50,'ref',50)
    for f in sorted(old.glob('task_d3_neareq/*/result.json')):
        j=E.read_json(f)
        for mode in ('anon_turn','win32'):
            if unrat(j[mode]['cert_upper_pp'])>=E.THRESHOLD:
                add('D3',f,j,mode,j[mode],'gap_1e5')
    require(len(targets)==15 and sum(t['task']=='D1K50' for t in targets)==1,'unexpected target list; expected 1 K50 + 14 near-equilibrium cells')
    return targets


def load(t,data_root,old):
    src=old/t['source'];require(sha256(src)==t['source_sha256'],'changed source record');j=E.read_json(src)
    n=Network(data_root,t['network']);sp=old/'snapshots'/t['regime']/t['network']/'interior'/'snapshot.npz'
    with np.load(sp,allow_pickle=False) as f:z={k:f[k] for k in f.files}
    g=full_graph(n,z['q'],z['oo'],z['ee'],z['d'],z['x'])
    bw=select_blind_legal_windows_v2(n,g,z['q'],z['x'],t['a'],t['b'],K_max=32,max_h=5)
    require([list(w) for w in bw]==j['blind_windows'],'blind window mismatch')
    if t['k_min']:
        _,_,lo,_=exact_markov_turns_and_windows(n,z['q'],z['oo'],z['ee'],z['w'],bw)
        bw=[w for w,l in zip(bw,lo) if l>=t['k_min']*UNIT*MARKOV_M]
        require(len(bw)==j['by_kmin'][str(t['k_min'])]['kept_windows'],'K50 membership mismatch')
    problem=E.make_problem(n,z,t['a'],t['b'],t['mode'],bw,False)
    return problem,sha256(sp),len(bw)


def job(t,data_root,old,out,lp_time,max_support,verify):
    id=E.task_id(t);path=out/'cases'/id/'result.json'
    problem,snapshot_sha,n_windows=load(t,data_root,old)
    if path.exists():d=E.read_json(path)
    else:
        require(not verify,'missing result '+id)
        d=E.find_witness(problem,t['lp_width_pp'],lp_time,max_support)
        d.update(target=t,snapshot_sha256=snapshot_sha,n_windows=n_windows)
        atomic_json(path,d)
    require(d['target']==t and d['snapshot_sha256']==snapshot_sha and d['n_windows']==n_windows,'result contract mismatch')
    gp=E.exact_check(problem,d['positive_witness']);gm=E.exact_check(problem,d['negative_witness']);low=gp-gm
    require(gp>=0>=gm and low==unrat(d['exact_lower_pp']),'invalid exact risk difference')
    require(low<=unrat(t['old_upper']),'witness lower exceeds Stage 9D upper')
    status='certified_open' if low>E.THRESHOLD else 'unresolved';require(d['status']==status,'status mismatch')
    print(f'[{"VERIFY" if verify else "TAIL"}] {id}: {status} L={float(low):.9g} U={float(unrat(t["old_upper"])):.9g} ({d["seconds"]:.2f}s)',flush=True)
    return dict(id=id,task=t['task'],network=t['network'],pair_id=t['pair_id'],mode=t['mode'],k_min=t['k_min'],
                status=status,exact_lower_pp=float(low),old_upper_pp=float(unrat(t['old_upper'])),n_windows=n_windows,
                capture=float(low/unrat(t['old_upper'])),seconds=d['seconds'])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root',type=Path,default=Path('/mnt/New_research1/Dataset/TransportationNetworks'))
    p.add_argument('--stage9d-out',type=Path,default=Path('outputs/stage9d_all'))
    p.add_argument('--stage9e-out',type=Path,default=Path('outputs/stage9e_full'))
    p.add_argument('--out',type=Path,default=Path('outputs/stage9e_tail'))
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--lp-time',type=float,default=30.)
    p.add_argument('--max-support',type=int,default=3000)
    p.add_argument('--plan',action='store_true')
    p.add_argument('--verify-only',action='store_true')
    a=p.parse_args();old=a.stage9d_out.resolve();out=a.out.resolve();targets=make_targets(old)
    require(1<=a.workers<=8 and a.lp_time>0,'invalid runtime settings')
    print(f'[PLAN] {VERSION}: {len(targets)} cells, <= {4*len(targets)} LP proposals, 0 training epochs, {a.workers} workers',flush=True)
    if a.plan:
        for t in targets:print(E.task_id(t),t['regime'],t['k_min'],t['lp_width_pp'])
        return
    # Assert unchanged and matching Stage 9D and Stage 9E code/input provenance.
    root=Path(__file__).resolve().parent;mf=E.read_json(old/'manifest.json');contract=mf['contract']
    for k,h in contract['code'].items():require(sha256(root/k)==h,'Stage 9D code mismatch '+k)
    for k,h in contract['inputs'].items():require(sha256((root if k=='stage9d_targets.json' else a.data_root)/k)==h,'input mismatch '+k)
    prev=a.stage9e_out.resolve();pmf=E.read_json(prev/'manifest.json');pv=E.read_json(prev/'verification.json')
    require(pmf['source_manifest_sha256']==sha256(old/'manifest.json') and pmf['code_sha256']==sha256(root/'stage9e_certified_lower.py'),'Stage 9E contract mismatch')
    require(pv['manifest_sha256']==sha256(prev/'manifest.json') and pv['certified_open']==pv['exact_checks']==82,'Stage 9E full verification incomplete')
    shots={f'{t["regime"]}/{t["network"]}':sha256(old/'snapshots'/t['regime']/t['network']/'interior'/'snapshot.npz') for t in targets}
    m=dict(version=VERSION,code_sha256=sha256(__file__),stage9d_manifest_sha256=sha256(old/'manifest.json'),
           stage9e_manifest_sha256=sha256(prev/'manifest.json'),stage9e_code_sha256=pmf['code_sha256'],targets=targets,
           snapshots=shots,lp_time=a.lp_time,max_support=a.max_support)
    mp=out/'manifest.json'
    if mp.exists():require(E.read_json(mp)==m,'output contract differs; use a new --out')
    else:
        require(not a.verify_only,'missing manifest');atomic_json(mp,m)
    start=time.monotonic();rows=[]
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        fs=[ex.submit(job,t,a.data_root.resolve(),old,out,a.lp_time,a.max_support,a.verify_only) for t in targets]
        for f in as_completed(fs):rows.append(f.result())
    rows.sort(key=lambda r:r['id'])
    if not a.verify_only:
        with (out/'summary.csv').open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    tag='verification' if a.verify_only else 'summary'
    res=dict(version=VERSION,total=len(rows),certified_open=sum(r['status']=='certified_open' for r in rows),
             unresolved=sum(r['status']=='unresolved' for r in rows),exact_checks=len(rows),seconds=round(time.monotonic()-start,3),
             manifest_sha256=sha256(mp))
    atomic_json(out/(tag+'.json'),res);print('[COMPLETE]',json.dumps(res),flush=True)


if __name__=='__main__':main()
