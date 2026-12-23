"""Stage 10.4 frozen-cohort audit runner. One subprocess per job."""
import os,sys
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[key]='1'
import argparse,csv,json,time,subprocess,traceback,hashlib
from pathlib import Path
from collections import Counter
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
# Optional local development source path; default is project root on server.
if os.environ.get('PATHRISK_SOURCE_ROOT'):ROOT=Path(os.environ['PATHRISK_SOURCE_ROOT']).resolve()
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(HERE))
# The legacy run_stage9d import uses resource on Linux. Shim only on Windows
# for local test; none of those memory-limit routines are called by Stage10.4.
if os.name=='nt':
    import types
    if 'resource' not in sys.modules:sys.modules['resource']=types.ModuleType('resource')
import numpy as np
from traffic_core import require,sha256,atomic_json
from run_stage9d import load_world_cache_9d
from geometry import shortest_support
from expanded import expanded_audit
from noise_audit import audit_cell

VERSION='10.4.0'
REF=json.loads((HERE/'reference.json').read_text(encoding='utf-8-sig'))
NETS=tuple(REF['snapshot_sha256'])
REGIMES=('R2_1pct_UE','R3_2pct_UE','R4_1pct_OD_UE')

def task_plan():
    tasks=[dict(id='A__'+n,group='A',network=n,keys=['A__'+n]) for n in NETS]
    for i,c in enumerate(REF['closed13']):
        key='B__'+c['network']+'__'+c['pair_id']
        tasks.append(dict(id=key,group='B',network=c['network'],index=i,keys=[key]))
    for i,c in enumerate(REF['cells']):
        key='C__'+c['network']+'__'+c['pair_id']+'__'+c['mode']
        require(set(c['regimes'])==set(REGIMES),'regime mismatch')
        tasks.append(dict(id=key,group='C',network=c['network'],index=i,keys=[key+'__'+r for r in REGIMES]))
    require(len(tasks)==45 and len({k for t in tasks for k in t['keys']})==99,'cohort corruption')
    return tasks

def check_hash(p,h):
    require(p.is_file(),f'missing required input: {p}')
    require(sha256(p)==h,f'input hash mismatch: {p}')

def preflight(a):
    for fn,h in REF['source_sha256'].items():check_hash(ROOT/fn,h)
    for fn,h in REF['stage9d_inputs'].items():check_hash((ROOT if fn=='stage9d_targets.json' else a.data_root)/fn,h)
    check_hash(a.snapshot_root/'manifest.json',REF['stage9d_manifest_sha256'])
    for n,files in REF['snapshot_sha256'].items():
        for fn,h in files.items():check_hash(a.snapshot_root/'snapshots'/'ref'/n/'interior'/fn,h)
    seen=set()
    for c in REF['cells']:
        for name,hashname in [('source','source_sha256'),('d1_source','d1_sha256')]:
            if c.get(name) and c[name] not in seen:
                check_hash(a.snapshot_root/c[name],c[hashname]);seen.add(c[name])
    print('[PREFLIGHT] frozen source, TNTP, Stage9D manifest, snapshots and D1/D2 source hashes PASS',flush=True)

def run_job(a,t):
    W=load_world_cache_9d(a.data_root,a.snapshot_root,t['network'],'ref','interior',audit_paths=True)
    n,z,*_=W
    require(np.array_equal(z['q'],np.rint(n.qoff*(2**30)).astype(np.int64)),'snapshot vs quantized OD mismatch')
    group=t['group']
    if group=='A':return [shortest_support(W)]
    if group=='B':
        c=REF['closed13'][t['index']]
        row=expanded_audit(W,c['a'],c['b'],a.lp_time,a.path_cap,a.expansion_cap)
        row.update(pair_id=c['pair_id'],a=c['a'],b=c['b'],stratum=c['stratum'],old_s9b2_upper_pp=c['old_s9b2_upper_pp'])
        return [row]
    c=REF['cells'][t['index']]
    rows=audit_cell(W,c)
    for row in rows:row.update(pair_id=c['pair_id'],mode=c['mode'],a=c['a'],b=c['b'])
    by={row['regime']:row for row in rows};return [by[r] for r in REGIMES]

def raw_path(a,t):return a.out/'raw'/(t['id']+'.json')
def record_valid(a,t):
    p=raw_path(a,t)
    if not p.is_file():return False
    try:
        r=json.loads(p.read_text(encoding='utf8'))
        return r['execution']=='completed' and r['job']==t['id'] and [v['key'] for v in r['records']]==t['keys']
    except Exception:return False

def body(a,t):
    start=time.monotonic()
    try:
        rows=run_job(a,t)
        require(len(rows)==len(t['keys']),'unexpected record count')
        records=[dict(row,key=k,group=t['group'],network=t['network']) for k,row in zip(t['keys'],rows)]
        result=dict(job=t['id'],execution='completed',seconds=time.monotonic()-start,records=records)
    except Exception:
        result=dict(job=t['id'],execution='error',seconds=time.monotonic()-start,traceback=traceback.format_exc(),records=[])
    atomic_json(raw_path(a,t),result)
    if result['execution']!='completed':print(result['traceback'],flush=True)
    return 0 if result['execution']=='completed' else 1

def summarize(a,tasks):
    counts={g:Counter() for g in 'ABC'};execution=Counter();flat=[]
    for t in tasks:
        p=raw_path(a,t)
        if not p.exists():
            execution['not_completed']+=len(t['keys']);continue
        r=json.loads(p.read_text(encoding='utf8'))
        execution[r['execution']]+=len(t['keys'])
        if record_valid(a,t):
            for row in r['records']:
                counts[t['group']][row['status']]+=1
                flat.append({k:row.get(k) for k in ('key','group','network','pair_id','mode','regime','status','lower_pp','upper_pp','strict_noise_pass','old_lower_pp','certified_lower_pp')})
    out=dict(planned_records=99,planned_jobs=45,recorded=len(flat),execution=dict(execution),
             by_group={k:dict(v) for k,v in counts.items()},scope='frozen cohort; no extrapolation to other cells')
    atomic_json(a.out/'summary.json',out)
    with (a.out/'summary.csv').open('w',newline='',encoding='utf8') as f:
        fields=['key','group','network','pair_id','mode','regime','status','lower_pp','upper_pp','strict_noise_pass','old_lower_pp','certified_lower_pp']
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(flat)
    return out

def manifest(a,tasks):
    data=dict(version=VERSION,reference_sha256=sha256(HERE/'reference.json'),source_root=str(ROOT),
              data_root=str(a.data_root),snapshot_root=str(a.snapshot_root),lp_time=a.lp_time,path_cap=a.path_cap,
              expansion_cap=a.expansion_cap,hard_seconds=a.hard_seconds,tasks=tasks,
              code={p.name:sha256(p) for p in HERE.glob('*.py')})
    p=a.out/'manifest.json'
    if p.exists():require(a.resume and json.loads(p.read_text(encoding='utf8'))==data,'output manifest mismatch or --resume missing; use a new output directory')
    else:
        require(not any(a.out.iterdir()),'refuse nonempty unmanifested output directory')
        atomic_json(p,data)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data-root',type=Path,default=Path('/mnt/New_research1/Dataset/TransportationNetworks'))
    ap.add_argument('--snapshot-root',type=Path,default=ROOT/'outputs'/'stage9d_all')
    ap.add_argument('--out',type=Path,default=ROOT/'outputs'/'stage10_4_smoke')
    ap.add_argument('--mode',choices=['smoke','full'],default='smoke');ap.add_argument('--selftest',action='store_true')
    ap.add_argument('--resume',action='store_true');ap.add_argument('--workers',type=int,choices=[1],default=1)
    ap.add_argument('--lp-time',type=float,default=90);ap.add_argument('--hard-seconds',type=float,default=900)
    ap.add_argument('--path-cap',type=int,default=1500);ap.add_argument('--expansion-cap',type=int,default=50000)
    ap.add_argument('--job',help=argparse.SUPPRESS)
    a=ap.parse_args()
    if a.selftest:
        from selftest import run
        run();return 0
    require(a.lp_time>0 and a.hard_seconds>0 and a.path_cap>0 and a.expansion_cap>0,'invalid limits')
    a.data_root=a.data_root.resolve();a.snapshot_root=a.snapshot_root.resolve();a.out=a.out.resolve()
    tasks=task_plan()
    if a.job:
        t=next(t for t in tasks if t['id']==a.job)
        return body(a,t)
    preflight(a)
    require(a.out!=a.snapshot_root and a.snapshot_root not in a.out.parents,'output must be outside frozen Stage9D root')
    a.out.mkdir(parents=True,exist_ok=True)
    # Atomic lock acquisition by mkdir. Stale lock after SIGKILL is documented.
    lock=a.out.parent/(a.out.name+'.stage10_4.lock')
    lock.mkdir()
    try:
        manifest(a,tasks);(a.out/'raw').mkdir(exist_ok=True);(a.out/'logs').mkdir(exist_ok=True)
        if a.mode=='smoke':
            C=next(t for t in tasks if t['group']=='C' and t['network']=='SiouxFalls' and REF['cells'][t['index']]['proof_kind']=='product_R2')
            selected=[tasks[0],next(t for t in tasks if t['group']=='B'),C]
        else:selected=tasks
        print(f'[PLAN] mode={a.mode} selected_jobs={len(selected)} selected_records={sum(len(t["keys"]) for t in selected)} full_jobs=45 full_records=99 workers=1 no training epochs',flush=True)
        start=time.monotonic()
        for i,t in enumerate(selected,1):
            if a.resume and record_valid(a,t):print(f'[{i}/{len(selected)}] {t["id"]} reused',flush=True);continue
            p=raw_path(a,t)
            if p.exists():p.unlink()
            cmd=[sys.executable,'-u',str(HERE/'run_stage10_4.py'),'--job',t['id'],'--data-root',str(a.data_root),'--snapshot-root',str(a.snapshot_root),
                '--out',str(a.out),'--lp-time',str(a.lp_time),'--hard-seconds',str(a.hard_seconds),'--path-cap',str(a.path_cap),'--expansion-cap',str(a.expansion_cap)]
            with (a.out/'logs'/(t['id']+'.log')).open('w',encoding='utf8') as f:
                try:
                    pr=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,timeout=a.hard_seconds)
                    if not p.exists():atomic_json(p,dict(job=t['id'],execution='error',returncode=pr.returncode,records=[]))
                except subprocess.TimeoutExpired:atomic_json(p,dict(job=t['id'],execution='hard_timeout',records=[]))
            r=json.loads(p.read_text(encoding='utf8'))
            print(f'[{i}/{len(selected)}] {t["id"]} {r["execution"]} '+','.join(row['status'] for row in r['records']),flush=True)
            summarize(a,tasks)
        out=summarize(a,tasks)
        print('[DONE] '+json.dumps(out)+' wall='+str(round(time.monotonic()-start,1))+'s',flush=True)
        return 0 if all(record_valid(a,t) for t in selected) else 2
    finally:lock.rmdir()

if __name__=='__main__':sys.exit(main())
