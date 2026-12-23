"""Stage 10.4.1: frozen-cohort exact dyadic witness repair; no optimization."""
import os, sys
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[k]='1'
import argparse, copy, csv, hashlib, json, time
from collections import Counter
from fractions import Fraction as F
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=Path(os.environ.get('PATHRISK_SOURCE_ROOT',HERE.parent)).resolve()
OLD_CODE=Path(os.environ.get('PATHRISK_STAGE104_ROOT',ROOT/'stage10_4')).resolve()
LOCK=json.loads((HERE/'lock.json').read_text(encoding='utf8'))
OPEN='certified_open_actual_gap'
THRESH=F(1,100000)
VERSION='10.4.1'

def need(ok,msg):
    if not ok:raise ValueError(msg)
def read(p):return json.loads(p.read_text(encoding='utf8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()).hexdigest()
def f(v):return F(int(v[0]),int(v[1]))
def rat(x):return [str(x.numerator),str(x.denominator)]
def check(p,h):
    need(p.is_file(),f'missing frozen file: {p}')
    need(sha(p)==h,f'frozen hash mismatch: {p}')
def json_write(p,obj):
    tmp=p.with_name(p.name+'.tmp')
    tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf8')
    os.replace(tmp,p)

def scale_cell(c,den):
    need(type(den) is int and den>=1,'invalid scaling denominator')
    need(c['proof_kind']=='product_R2','repair only archived product R2 proof')
    c2=copy.deepcopy(c);p=c2['proof']
    p['exact_lower_pp']=rat(f(p['exact_lower_pp'])/den)
    for name in ('positive_witness','negative_witness'):
        p[name]=[[key,rat(f(v)/den)] for key,v in p[name]]
    return c2

def validate_row(r):
    # Check decisions from exact values, not floating convenience fields.
    st=r['settings'];dx=F(str(st['delta_x']));ds=F(str(st['delta_sensor']));eps=F(str(st['ue_eps']))
    need(eps==F(1,10000) and dx>=0 and ds>=0 and F(str(st['delta_q']))>=0,'unexpected regime')
    need(r['od_unchanged'] and len(r['deviation'])==len(r['actual_gaps'])==2,'two fixed-OD worlds required')
    strict=all(not d['zero_violation'] and F(0)<=f(d['link_ratio'])<=dx and F(0)<=f(d['sensor_ratio'])<=ds for d in r['deviation'])
    need(strict==r['strict_noise_pass'],'noise decision mismatch')
    states=[]
    for g in r['actual_gaps']:
        tl,th,sl,sh=map(lambda k:int(g[k]),('tstt_lo','tstt_hi','sptt_lo','sptt_hi'))
        need(0<tl<=th and 0<=sl<=sh,'invalid cost enclosure')
        lo=max(F(0),1-F(sh,tl));hi=1-F(sl,th)
        need(lo==f(g['gap_lower']) and hi==f(g['gap_upper']) and lo<=hi,'gap arithmetic mismatch')
        need(f(g['limit'])==eps,'gap threshold mismatch')
        state='certified_pass' if hi<=eps else ('certified_fail' if lo>eps else 'unresolved_boundary')
        need(state==g['status'],'gap decision mismatch')
        states.append(state)
    want=('unresolved_strict_noise' if not strict else OPEN if all(s=='certified_pass' for s in states)
          else 'old_witness_actual_gap_failed' if any(s=='certified_fail' for s in states) else 'unresolved_actual_gap')
    need(want==r['status'],'classification mismatch')
    need(f(r['old_lower_pp'])>THRESH,'nonpositive/subthreshold candidate width')
    need(f(r['certified_lower_pp'])==(f(r['old_lower_pp']) if want==OPEN else 0),'certified width mismatch')

def choose(original,attempts):
    # Preserve EVERY original positive row exactly. Other rows use strongest
    # among actually verified tested candidates; no monotonic-gap assumption.
    if original['status']==OPEN:return dict(action='retained_original',denominator=1,final=original)
    ok=[(a['denominator'],r) for a in attempts for r in a['records'] if r['key']==original['key'] and r['status']==OPEN]
    if not ok:return dict(action='unresolved_after_search',denominator=None,final=original)
    den,r=max(ok,key=lambda t:(f(t[1]['certified_lower_pp']),-t[0]))
    return dict(action='repaired',denominator=den,final=r)

def selftest():
    # No data needed. Exact rescaling, preserve, strongest feasible, failure.
    c={'proof_kind':'product_R2','proof':{'exact_lower_pp':rat(F(1,2)),'positive_witness':[[[1,2],rat(F(3,7))]],'negative_witness':[[[2,3],rat(F(-2,7))]]}}
    c2=scale_cell(c,4)
    need(f(c2['proof']['exact_lower_pp'])==F(1,8) and f(c2['proof']['positive_witness'][0][1])==F(3,28) and f(c2['proof']['negative_witness'][0][1])==F(-1,14),'exact scaling')
    need(f(c['proof']['exact_lower_pp'])==F(1,2),'source mutated')
    o={'key':'x','status':'unresolved_strict_noise','certified_lower_pp':rat(F(0))}
    def a(den,ok):
        return {'denominator':den,'records':[{'key':'x','status':OPEN if ok else 'old_witness_actual_gap_failed','certified_lower_pp':rat(F(1,2*den) if ok else F(0))}]}
    need(choose(o,[a(2,False),a(4,True),a(8,False),a(16,True)])['denominator']==4,'nonmonotonic candidate selection')
    need(choose(o,[a(2,False)])['action']=='unresolved_after_search','unresolved handling')
    op=a(1,True)['records'][0]
    need(choose(op,[a(2,True)])['final']==op,'old certification preservation')
    print('[SELFTEST PASS] exact signed scaling, immutability, nonmonotonic selection, unresolved and preservation',flush=True)

def preflight(a):
    for fn,h in LOCK['stage104_code_sha256'].items():check(OLD_CODE/fn,h)
    check(OLD_CODE/'reference.json',LOCK['stage104_reference_sha256'])
    for fn,h in LOCK['stage104_result_sha256'].items():check(a.stage104_root/fn,h)
    # Imports only after verifying frozen Stage 10.4 bytes.
    sys.path.insert(0,str(ROOT));sys.path.insert(0,str(OLD_CODE))
    import run_stage10_4 as old
    old.preflight(a)
    m=read(a.stage104_root/'manifest.json')
    need(m['version']==LOCK['stage104_version'] and m['reference_sha256']==LOCK['stage104_reference_sha256'] and m['code']==LOCK['stage104_code_sha256'],'old manifest mismatch')
    need(m['tasks']==old.task_plan(),'old task plan mismatch')
    tasks=[];original={};repair=[]
    for t in m['tasks']:
        job=read(a.stage104_root/'raw'/(t['id']+'.json'))
        need(job['job']==t['id'] and job['execution']=='completed' and [r['key'] for r in job['records']]==t['keys'],'old raw job mismatch')
        if t['group']!='C':continue
        tasks.append(t);c=old.REF['cells'][t['index']]
        for r in job['records']:
            need(r['key'] not in original and r['network']==c['network'] and r['pair_id']==c['pair_id'] and r['mode']==c['mode'] and r['settings']==c['regimes'][r['regime']],'old case/settings mismatch')
            need(f(r['old_lower_pp'])==f(c['proof']['exact_lower_pp']),'old proof width mismatch')
            validate_row(r);original[r['key']]=r
        if any(r['status']!=OPEN for r in job['records']):
            need(c['proof_kind']=='product_R2','unexpected repair proof type');repair.append(t)
    need(len(tasks)==27 and len(original)==81,'frozen C cohort size mismatch')
    need(sum(r['status']==OPEN for r in original.values())==LOCK['expected_original_open'],'old open count mismatch')
    need([t['id'] for t in repair]==LOCK['repair_jobs'],'repair cohort mismatch')
    need(len(repair)==5 and LOCK['alpha_denominators']==[2,4,8,16],'repair plan mismatch')
    print('[PREFLIGHT] Stage10.4 code, results, original data, 81 old decisions and 5 repair jobs verified',flush=True)
    return old,tasks,original,repair

def audit_job(a,old,t,original):
    import numpy as np
    c=old.REF['cells'][t['index']]
    W=old.load_world_cache_9d(a.data_root,a.snapshot_root,t['network'],'ref','interior',audit_paths=True)
    n,z,*_=W
    need(np.array_equal(z['q'],np.rint(n.qoff*(2**30)).astype(np.int64)),'snapshot OD mismatch')
    attempts=[]
    for den in [1]+LOCK['alpha_denominators']:
        cc=scale_cell(c,den);w=f(cc['proof']['exact_lower_pp'])
        # A below-threshold candidate cannot be a positive certificate.
        if w<=THRESH:
            attempts.append(dict(denominator=den,proof_sha256=digest(cc['proof']),status='below_width_threshold',records=[]))
            continue
        rows=old.audit_cell(W,cc)
        by={r['regime']:r for r in rows};records=[]
        need(set(by)==set(old.REGIMES),'candidate missing regime')
        for key,regime in zip(t['keys'],old.REGIMES):
            r=dict(by[regime],key=key,group='C',network=t['network'],pair_id=c['pair_id'],mode=c['mode'],a=c['a'],b=c['b'])
            validate_row(r)
            need(f(r['old_lower_pp'])==w,'scaled width mismatch')
            if den==1:need(r==original[key],'original candidate replay mismatch')
            records.append(r)
        attempts.append(dict(denominator=den,proof_sha256=digest(cc['proof']),status='audited',records=records))
    need(attempts[0]['status']=='audited','original replay not audited')
    choices={k:choose(original[k],attempts[1:]) for k in t['keys']}
    proofs={}
    for v in choices.values():
        if v['action']=='repaired':
            den=v['denominator'];proofs[str(den)]=scale_cell(c,den)['proof']
    return dict(job=t['id'],execution='completed',keys=t['keys'],attempts=attempts,choices=choices,selected_scaled_proofs=proofs)

def raw_read(a,t):
    p=a.out/'raw'/(t['id']+'.json')
    if not p.exists():return None
    q=read(p);r=q['payload']
    need(q['sha256']==digest(r) and r['job']==t['id'] and r['execution']=='completed' and r['keys']==t['keys'],'saved repair job integrity mismatch')
    return r

def check_saved(old,t,original,r):
    # Structural and exact-decision integrity on resume; full witness replay in verify-only.
    c=old.REF['cells'][t['index']]
    need([a['denominator'] for a in r['attempts']]==[1]+LOCK['alpha_denominators'],'saved candidate grid mismatch')
    for a in r['attempts']:
        den=a['denominator'];p=scale_cell(c,den)['proof'];w=f(p['exact_lower_pp'])
        need(a['proof_sha256']==digest(p),'scaled proof hash mismatch')
        if w<=THRESH:
            need(a['status']=='below_width_threshold' and not a['records'],'threshold skip mismatch');continue
        need(a['status']=='audited' and [x['key'] for x in a['records']]==t['keys'],'saved candidate rows mismatch')
        for x in a['records']:
            validate_row(x)
            o=original[x['key']]
            need(f(x['old_lower_pp'])==w and all(x[k]==o[k] for k in ('settings','network','pair_id','mode','regime','proof_kind','source','source_sha256','a','b','group')),'candidate metadata mismatch')
            if den==1:need(x==o,'original replay mismatch')
    choices={k:choose(original[k],r['attempts'][1:]) for k in t['keys']}
    need(choices==r['choices'],'saved choices mismatch')
    proofs={str(v['denominator']):scale_cell(c,v['denominator'])['proof'] for v in choices.values() if v['action']=='repaired'}
    need(proofs==r['selected_scaled_proofs'],'selected proof mismatch')

def ledger(a,old,tasks,original,repair):
    jobs={}
    for t in repair:
        r=raw_read(a,t)
        if r is not None:check_saved(old,t,original,r);jobs[t['id']]=r
    rows=[]
    for t in tasks:
        for k in t['keys']:
            o=original[k]
            if o['status']==OPEN:
                ch=choose(o,[])
            elif t['id'] in jobs:ch=jobs[t['id']]['choices'][k]
            else:ch=dict(action='pending_repair',denominator=None,final=o)
            rows.append(dict(key=k,original=o,**ch))
    acts=Counter(r['action'] for r in rows)
    states=Counter(r['final']['status'] for r in rows)
    summary=dict(version=VERSION,planned_jobs=5,completed_jobs=len(jobs),planned_repair_cell_records=15,
                 audited_repair_cell_records=3*len(jobs),planned_candidate_audits=25,
                 completed_candidate_audits=sum(len(j['attempts']) for j in jobs.values()),unified_records=81,
                 original_open=67,original_unresolved=14,actions=dict(acts),final_statuses=dict(states),
                 final_open=states[OPEN],complete=len(jobs)==5,scope='frozen 27 cells x 3 regimes; existence lower bounds only; fixed OD even in R4')
    return rows,summary

def write_ledger(a,rows,summary):
    json_write(a.out/'unified81.json',rows);json_write(a.out/'summary.json',summary)
    p=a.out/'unified81.csv';tmp=p.with_name(p.name+'.tmp')
    fields=['key','network','pair_id','mode','regime','original_status','final_status','action','alpha_denominator','original_witness_width_pp','original_certified_lower_pp','final_certified_lower_pp','final_max_gap_upper','final_strict_noise_pass']
    with tmp.open('w',newline='',encoding='utf8') as fobj:
        writer=csv.DictWriter(fobj,fieldnames=fields);writer.writeheader()
        for row in rows:
            o=row['original'];r=row['final']
            writer.writerow(dict(key=row['key'],network=o['network'],pair_id=o['pair_id'],mode=o['mode'],regime=o['regime'],
                 original_status=o['status'],final_status=r['status'],action=row['action'],alpha_denominator=row['denominator'],
                 original_witness_width_pp=str(f(o['old_lower_pp'])),original_certified_lower_pp=str(f(o['certified_lower_pp'])),
                 final_certified_lower_pp=str(f(r['certified_lower_pp'])),final_max_gap_upper=str(max(f(g['gap_upper']) for g in r['actual_gaps'])),
                 final_strict_noise_pass=r['strict_noise_pass']))
    os.replace(tmp,p)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--selftest',action='store_true');ap.add_argument('--verify-only',action='store_true')
    ap.add_argument('--mode',choices=('smoke','full'),default='smoke');ap.add_argument('--resume',action='store_true');ap.add_argument('--workers',type=int,choices=[1],default=1)
    ap.add_argument('--data-root',type=Path,default=Path('/mnt/New_research1/Dataset/TransportationNetworks'))
    ap.add_argument('--snapshot-root',type=Path,default=ROOT/'outputs'/'stage9d_all')
    ap.add_argument('--stage104-root',type=Path,default=ROOT/'outputs'/'stage10_4_full')
    ap.add_argument('--out',type=Path,default=ROOT/'outputs'/'stage10_4_1_full')
    a=ap.parse_args()
    if a.selftest:selftest();return 0
    for k in ('data_root','snapshot_root','stage104_root','out'):setattr(a,k,getattr(a,k).resolve())
    for frozen in (a.data_root,a.snapshot_root,a.stage104_root,OLD_CODE,HERE):
        need(a.out!=frozen and frozen not in a.out.parents and a.out not in frozen.parents,'output overlaps frozen input')
    old,tasks,original,repair=preflight(a)
    manifest=dict(version=VERSION,code_sha256=sha(Path(__file__).resolve()),lock_sha256=sha(HERE/'lock.json'),
                  data_root=str(a.data_root),snapshot_root=str(a.snapshot_root),stage104_root=str(a.stage104_root),stage104_code=str(OLD_CODE),jobs=[t['id'] for t in repair])
    if a.verify_only:
        need(read(a.out/'manifest.json')==manifest,'verification manifest mismatch')
        for t in repair:
            saved=raw_read(a,t);need(saved is not None,'missing repair job')
            check_saved(old,t,original,saved)
            need(audit_job(a,old,t,original)==saved,'exact witness replay mismatch '+t['id'])
            print('[VERIFY PASS]',t['id'],flush=True)
        rows,s=ledger(a,old,tasks,original,repair)
        need(read(a.out/'unified81.json')==rows and read(a.out/'summary.json')==s,'ledger mismatch')
        print('[VERIFY DONE]',json.dumps(s),flush=True);return 0
    a.out.mkdir(parents=True,exist_ok=True)
    lock=a.out.parent/(a.out.name+'.stage10_4_1.lock');lock.mkdir()
    try:
        mf=a.out/'manifest.json'
        if mf.exists():need(a.resume and read(mf)==manifest,'manifest mismatch / resume required')
        else:
            need(not any(a.out.iterdir()),'refuse nonempty output without manifest');json_write(mf,manifest)
        (a.out/'raw').mkdir(exist_ok=True)
        selected=[next(t for t in repair if t['id']=='C__SiouxFalls__s000__od_link')] if a.mode=='smoke' else repair
        print(f'[PLAN] mode={a.mode} selected_jobs={len(selected)}/5 cell_records={3*len(selected)}/15 candidate_audits={5*len(selected)}/25 unified_records=81 workers=1 no training',flush=True)
        start=time.monotonic()
        for i,t in enumerate(selected,1):
            r=raw_read(a,t)
            if r is not None:check_saved(old,t,original,r);print(f'[{i}/{len(selected)}] {t["id"]} reused',flush=True)
            else:
                ts=time.monotonic();r=audit_job(a,old,t,original);check_saved(old,t,original,r)
                json_write(a.out/'raw'/(t['id']+'.json'),dict(sha256=digest(r),payload=r))
                print(f'[{i}/{len(selected)}] {t["id"]} '+','.join(f'{v["action"]}:1/{v["denominator"]}' for v in r['choices'].values())+f' elapsed={time.monotonic()-ts:.1f}s',flush=True)
            rows,s=ledger(a,old,tasks,original,repair);write_ledger(a,rows,s)
        rows,s=ledger(a,old,tasks,original,repair);write_ledger(a,rows,s)
        print('[DONE]',json.dumps(s),f'wall={time.monotonic()-start:.1f}s',flush=True)
        need(a.mode!='full' or s['complete'],'incomplete full run')
        return 0
    finally:lock.rmdir()
if __name__=='__main__':sys.exit(main())
