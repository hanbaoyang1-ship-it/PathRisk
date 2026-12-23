"""Frozen D1 full-simple-path closure audit, Stage 10.5."""
import os,sys
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[k]='1'
import argparse,csv,json,time,subprocess,traceback,hashlib
from collections import Counter
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=Path(os.environ.get('PATHRISK_SOURCE_ROOT',str(HERE.parent))).resolve()
S104=Path(os.environ.get('PATHRISK_STAGE104_ROOT',str(ROOT/'stage10_4'))).resolve()
sys.path[:0]=[str(HERE),str(S104),str(ROOT)]
if os.name=='nt':
    import types
    if 'resource' not in sys.modules:sys.modules['resource']=types.ModuleType('resource')
import numpy as np
from fractions import Fraction as F
from traffic_core import require,sha256,atomic_json
from precision import UNIT,rat,unrat
from run_stage9d import load_world_cache_9d
from certificate import THRESH,sensor_data,reduced_data,fast_bound,priced_full,fallback

REF=json.loads((HERE/'reference.json').read_text(encoding='utf-8-sig'))
TASKS=REF['targets']

def check(p,h):require(p.is_file() and sha256(p)==h,f'input missing / hash mismatch: {p}')
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def preflight(a):
    for f,h in REF['source_sha256'].items():check(ROOT/f,h)
    for f,h in REF['stage104_sha256'].items():check(S104/f,h)
    for f,h in REF['stage9d_inputs'].items():check((ROOT if f=='stage9d_targets.json' else a.data_root)/f,h)
    check(a.snapshot_root/'manifest.json',REF['stage9d_manifest_sha256'])
    for n,files in REF['snapshot_sha256'].items():
        for f,h in files.items():check(a.snapshot_root/'snapshots'/'ref'/n/'interior'/f,h)
    actual=[]
    for f,h in sorted(REF['d1_sha256'].items()):
        check(a.snapshot_root/f,h);d=read(a.snapshot_root/f)
        c={k:d[k] for k in ('network','pair_id','a','b','stratum')};c['source']=f;name=d['network']+'__'+d['pair_id']
        def closed(r):return r.get('cert_upper_pp') is not None and unrat(r['cert_upper_pp'])<=THRESH
        if closed(d['anon_turn']):actual.append(dict(c,id=name+'__ANON_TURN',mode='ANON_TURN',ks=[],old_upper=d['anon_turn']['cert_upper_pp']))
        ks=[k for k in (0,10,50) if closed(d['by_kmin'][str(k)]['win32'])]
        if ks:actual.append(dict(c,id=name+'__WIN32',mode='WIN32',ks=ks,old_upper=d['by_kmin'][str(max(ks))]['win32']['cert_upper_pp']))
    require(len(REF['d1_sha256'])==46 and len(actual)==25 and actual==TASKS and sum(max(1,len(t['ks'])) for t in actual)==58,'frozen cohort selection mismatch')
    print('[PREFLIGHT] frozen 46 historical D1 rows, 25 jobs / 58 old closure records, snapshots, inputs and dependencies PASS',flush=True)

def proof(a,t,old=None):
    d=read(a.snapshot_root/t['source'])
    W=load_world_cache_9d(a.data_root,a.snapshot_root,t['network'],'ref','interior',audit_paths=True)
    n,z,g,*_=W
    require(np.array_equal(z['q'],np.rint(n.qoff*UNIT).astype(np.int64)),'quantized OD mismatch')
    require(t['a']!=t['b'] and 0<=t['a']<n.m and 0<=t['b']<n.m,'invalid target')
    S=sensor_data(W,d,t);rd=reduced_data(W)
    U,fast=fast_bound(W,t,S,rd)
    fast_U=U;outer=None;priced=None;method='reduced_cost_extension'
    if U>THRESH:
        V,priced=priced_full(W,t,S,rd)
        if V<U:U=V;method='full_graph_reduced_cost_pricing'
    if U>THRESH:
        if old is None:
            V,outer=fallback(W,t,S,a.column_cap,a.lp_time)
        elif old['outer'] and old['outer']['dual']:
            V,outer=fallback(W,t,S,a.column_cap,a.lp_time,replay=old['outer']['dual'])
        else:V=F(100);outer=old['outer']
        if V<U:U=V;method='full_cyclic_product_outer'
    status='certified_closed_full_simple' if U<=THRESH else 'unresolved_full_simple'
    res=dict(target=t,status=status,method=method,cert_upper_pp=rat(U),upper_pp=float(U),fast_upper_pp=rat(fast_U),fast=fast,
             sensor_patterns=len(S[0]),release_masks=S[4],priced=priced,outer=outer,scope='exact fixed OD/link/sensor; full legal simple paths; omitted suppressed-window constraints')
    if old is not None:
        for k in ('target','status','method','cert_upper_pp','fast_upper_pp','fast','sensor_patterns','release_masks','priced'):
            require(res[k]==old[k],f'verify mismatch {t["id"]}: {k}')
        if old['outer'] and old['outer']['dual']:
            require(outer and outer['rows']==old['outer']['rows'] and outer['columns']==old['outer']['columns'],'outer replay dimensions')
    return res

def raw(a,t):return a.out/'raw'/(t['id']+'.json')
def valid(a,t):
    p=raw(a,t)
    if not p.is_file():return False
    try:
        r=read(p);return r['execution']=='completed' and r['job']==t['id'] and r['result']['target']==t
    except (ValueError,KeyError,TypeError):return False

def body(a,t):
    start=time.monotonic()
    try:
        r=proof(a,t);out=dict(job=t['id'],execution='completed',seconds=time.monotonic()-start,result=r)
    except Exception:
        out=dict(job=t['id'],execution='error',seconds=time.monotonic()-start,traceback=traceback.format_exc())
        print(out['traceback'],flush=True)
    atomic_json(raw(a,t),out)
    return 0 if out['execution']=='completed' else 2

def summarize(a):
    jobs=Counter();flat=[]
    for t in TASKS:
        r=read(raw(a,t)) if raw(a,t).is_file() else {}
        done=valid(a,t)
        row=r['result'] if done else {}
        status=row.get('status',r.get('execution','not_completed'))
        jobs[status]+=1
        original=read(a.snapshot_root/t['source'])
        for k in t['ks'] or [None]:
            old=original['anon_turn'] if k is None else original['by_kmin'][str(k)]['win32']
            flat.append(dict(job=t['id'],network=t['network'],pair_id=t['pair_id'],mode=t['mode'],k_min=k,
                             old_upper_pp=float(unrat(old['cert_upper_pp'])),status=status,upper_pp=row.get('upper_pp'),
                             exact_upper_pp=json.dumps(row['cert_upper_pp']) if done else None,method=row.get('method')))
    counts=Counter(f['status'] for f in flat)
    s=dict(version='10.5',planned_jobs=25,completed_jobs=sum(valid(a,t) for t in TASKS),planned_historical_records=58,
           job_statuses=dict(jobs),record_statuses=dict(counts),complete=all(valid(a,t) for t in TASKS),
           scope='frozen D1 historical closures only; 58 rows are not independent; no open inference from unresolved')
    atomic_json(a.out/'summary.json',s)
    with (a.out/'summary.csv').open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(flat[0]));w.writeheader();w.writerows(flat)
    return s

def manifest(a):
    return dict(version='10.5',code={p.name:sha256(p) for p in HERE.glob('*.py')},
                reference=sha256(HERE/'reference.json'),source_root=str(ROOT),stage104_root=str(S104),data_root=str(a.data_root),
                snapshot_root=str(a.snapshot_root),column_cap=a.column_cap,lp_time=a.lp_time,hard_seconds=a.hard_seconds,tasks=TASKS)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root',type=Path,default=Path('/mnt/New_research1/Dataset/TransportationNetworks'))
    p.add_argument('--snapshot-root',type=Path,default=ROOT/'outputs'/'stage9d_all')
    p.add_argument('--out',type=Path,default=ROOT/'outputs'/'stage10_5_full')
    p.add_argument('--mode',choices=['smoke','full'],default='smoke')
    p.add_argument('--workers',type=int,choices=[1],default=1);p.add_argument('--resume',action='store_true')
    p.add_argument('--selftest',action='store_true');p.add_argument('--verify-only',action='store_true')
    p.add_argument('--lp-time',type=float,default=90);p.add_argument('--column-cap',type=int,default=350000)
    p.add_argument('--hard-seconds',type=float,default=900);p.add_argument('--job',help=argparse.SUPPRESS)
    a=p.parse_args()
    if a.selftest:
        from selftest import run
        run();return 0
    require(a.lp_time>0 and a.column_cap>0 and a.hard_seconds>0,'invalid budget')
    a.data_root=a.data_root.resolve();a.snapshot_root=a.snapshot_root.resolve();a.out=a.out.resolve()
    require(a.out!=a.snapshot_root and a.snapshot_root not in a.out.parents,'output within immutable Stage9D root')
    if a.job:return body(a,next(t for t in TASKS if t['id']==a.job))
    preflight(a)
    m=manifest(a)
    if a.verify_only:
        require(read(a.out/'manifest.json')==m,'verification manifest mismatch')
        start=time.monotonic();verified=0
        for t in TASKS:
            if not valid(a,t):continue
            proof(a,t,read(raw(a,t))['result']);verified+=1
            print(f'[VERIFY {verified}/25] {t["id"]} PASS',flush=True)
        s=summarize(a);require(verified==s['completed_jobs'],'verification count mismatch')
        atomic_json(a.out/'verification.json',dict(verified=verified,complete=verified==25,all_completed_proofs_replayed=True,seconds=time.monotonic()-start))
        print(f'[VERIFY DONE] {verified}/25 exact bound replays',flush=True)
        return 0 if verified==25 else 2
    a.out.mkdir(parents=True,exist_ok=True)
    lock=a.out.parent/(a.out.name+'.stage10_5.lock');lock.mkdir()
    try:
        mp=a.out/'manifest.json'
        if mp.exists():require(a.resume and read(mp)==m,'resume manifest mismatch, use new output')
        else:
            require(not any(a.out.iterdir()),'refuse nonempty output');atomic_json(mp,m)
        (a.out/'raw').mkdir(exist_ok=True);(a.out/'logs').mkdir(exist_ok=True)
        smoke={'SiouxFalls__s001__WIN32','SiouxFalls__s004__ANON_TURN','Eastern-Massachusetts__s009__WIN32'}
        tasks=TASKS if a.mode=='full' else [t for t in TASKS if t['id'] in smoke]
        print(f'[PLAN] mode={a.mode} selected={len(tasks)}/25 historical_records={sum(max(1,len(t["ks"])) for t in tasks)}/58 workers=1 no training',flush=True)
        start=time.monotonic()
        for i,t in enumerate(tasks,1):
            if a.resume and valid(a,t):
                print(f'[{i}/{len(tasks)}] {t["id"]} reused',flush=True);continue
            f=raw(a,t)
            if f.is_file():f.unlink()
            cmd=[sys.executable,'-u',str(HERE/'run_stage10_5.py'),'--job',t['id'],'--data-root',str(a.data_root),
                 '--snapshot-root',str(a.snapshot_root),'--out',str(a.out),'--lp-time',str(a.lp_time),'--column-cap',str(a.column_cap),
                 '--hard-seconds',str(a.hard_seconds)]
            with (a.out/'logs'/(t['id']+'.log')).open('w',encoding='utf8') as log:
                try:
                    pr=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,timeout=a.hard_seconds)
                    if not f.exists():atomic_json(f,dict(job=t['id'],execution='error',returncode=pr.returncode))
                except subprocess.TimeoutExpired:atomic_json(f,dict(job=t['id'],execution='hard_timeout'))
            r=read(f);rr=r.get('result',{})
            print(f'[{i}/{len(tasks)}] {t["id"]} {rr.get("status",r["execution"])} U={rr.get("upper_pp")} {rr.get("method","")} seconds={r.get("seconds",0):.1f}',flush=True)
            summarize(a)
        print('[DONE] '+json.dumps(summarize(a))+f' wall={time.monotonic()-start:.1f}s',flush=True)
        return 0 if all(valid(a,t) for t in tasks) else 2
    finally:lock.rmdir()

if __name__=='__main__':sys.exit(main())
