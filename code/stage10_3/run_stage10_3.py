"""Stage10.3: targeted logical fixes, frozen tasks, fail-closed resumable runner."""
import argparse
import csv
import hashlib
import json
import os
import platform
from pathlib import Path
import subprocess
import sys
import time
import traceback
from collections import Counter
from fractions import Fraction as F

for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS"):
    os.environ[key]="1"

HERE=Path(__file__).resolve().parent
ROOT=Path(os.environ.get("PATHRISK_PROJECT_ROOT",str(HERE.parent))).resolve()
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(HERE))
# Stage9B2 imports POSIX resource even though the toy tests never use it. Only
# permit a no-op import shim on Windows for selftest, never for production.
if sys.platform=="win32" and "--selftest" in sys.argv:
    import types
    sys.modules.setdefault("resource",types.ModuleType("resource"))

import numpy as np
import scipy
from traffic_core import require, atomic_json
from precision import rat, unrat
from engine import (read,digest,snapshot_folder,snapshot_fingerprint,get_world,prepared_world,
                    audited_gap,interval,censor_task,verify_upper,classify,THRESHOLD,GAP_LIMIT)
import fixed_core as core
import lower
import toy_tests as toy
from primal_witness import verify_exact_rational_witness_od_link

REF=read(HERE/"reference.json")
VERSION=REF["version"]
A=[dict(group="A",index=i,id=f"A{i+1:02d}__{name}") for i,name in enumerate(toy.A_NAMES)]
B=[dict(REF["censor"],group="B",k=k,id=f"B__Eastern-Massachusetts__s009__k{k}") for k in (0,10,50)]
C=[dict(t,group="C",mode=mode,id=f"C__{t['network']}__{t['pair_id']}__{mode}")
   for t in REF["neareq_win"] for mode in ("od_link","anon_turn","win16","win32")]
D=[dict(t,group="D",mode="od_link",id=f"D__{t['network']}__{t['pair_id']}") for t in REF["closed104"]]
E=[dict(group="E",index=i,id=f"E{i+1:02d}__{name}") for i,name in enumerate(toy.E_NAMES)]
JOBS=A+E+B+C+D  # inexpensive regressions first
BYID={j["id"]:j for j in JOBS}
SMOKE={j["id"] for j in A+E+[B[-1],C[0],next(t for t in D if t["network"]=="Barcelona")]}
require(len(JOBS)==len(BYID)==133 and len(SMOKE)==17,"task plan counts")
PRODUCTION_GROUPS={"B","C","D"}


def code_fingerprints():
    return {p.name:digest(p) for p in sorted(HERE.iterdir()) if p.suffix in {".py",".json"}}


def preflight(args):
    if sys.platform=="win32":
        raise RuntimeError("Production Stage10.3 uses the original Linux Stage9D environment. Use --selftest on Windows.")
    for fname,sha in REF["source_sha256"].items():
        require(digest(ROOT/fname)==sha,"original source mismatch: "+fname)
    for fname,sha in REF["stage9d_inputs"].items():
        p=ROOT/fname if fname=="stage9d_targets.json" else Path(args.data_root)/fname
        require(digest(p)==sha,"original dataset/targets mismatch: "+str(p))
    for n,files in REF["snapshot_sha256"].items():
        require(snapshot_fingerprint(snapshot_folder(args.snapshot_root,n,"ref"))==files,"frozen Stage9D snapshot mismatch "+n)
    # Prior 46 are not counted as new jobs; each archived exact certificate and
    # its raw-byte identity must match the original Stage9D output.
    for row in REF["prior46"]:
        p=Path(args.snapshot_root)/"task_d1_markov_privacy"/(row["network"]+"__"+row["pair_id"])/"result.json"
        require(digest(p)==row["old_d1_sha256"],"prior D1 mismatch: "+str(p))
        d=read(p)
        require(d["a"]==row["a"] and d["b"]==row["b"] and d["od_witness"]["rational_ok"],"prior OD metadata")
        require(unrat(d["od_witness"]["exact_lower_pp"])==unrat(row["lower"])>THRESHOLD and
                unrat(d["od_link"]["cert_upper_pp"])==unrat(row["upper"]),"prior 46 bounds")
    p=Path(args.snapshot_root)/"task_d1_markov_privacy/Eastern-Massachusetts__s009/result.json"
    require(digest(p)==REF["censor"]["old_d1_sha256"],"old censor source mismatch")
    require(read(p)["blind_windows"]==REF["censor"]["patterns"],"old censor patterns mismatch")
    print("[PREFLIGHT] original Stage9D code, TNTP bytes, 5 snapshots, 46 prior D1 certificates, censor patterns: PASS",flush=True)


def settings(args):
    return dict(version=VERSION,threshold=rat(THRESHOLD),gap_limit=GAP_LIMIT,
                python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,
                code=code_fingerprints(),data_root=str(Path(args.data_root).resolve()),
                snapshot_root=str(Path(args.snapshot_root).resolve()),
                lp_time=args.lp_time,witness_time=args.witness_time,hard_seconds=args.hard_seconds,
                prep_hard_seconds=args.prep_hard_seconds,workers=1,tasks=JOBS)


def canonical_hash(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()


def load_manifest(args):
    p=Path(args.out)/"manifest.json"
    obj=settings(args)
    new=dict(contract=obj,identity=canonical_hash(obj))
    if p.exists():
        require(args.resume or args.mode=="verify","output already exists: use --resume or new --out")
        require(read(p)==new,"resume manifest differs. Use exact original settings or a new --out.")
    else:
        require(args.mode!="verify","no existing manifest")
        atomic_json(p,new)
    return new["identity"]


def problem_inputs(args,t):
    if t["group"]=="C":
        prep=read(Path(args.out)/"prep_winnipeg.json")
        require(prep["status"]=="gap_pass","strict-gap snapshot missing")
        folder=snapshot_folder(args.out,"Winnipeg","gap_1e5_fixed")
        fp=snapshot_fingerprint(folder);require(fp==prep["files"],"prep cache hash mismatch")
        W=get_world(args.data_root,args.out,"Winnipeg","gap_1e5_fixed")
        gap=audited_gap(W[0],W[1])
        require(gap["relative_gap"]<=GAP_LIMIT and gap["independent_shortest_gap"]<=GAP_LIMIT and W[-1]["final_gap"]<=GAP_LIMIT,"C post-load gap failed")
    else:
        folder=snapshot_folder(args.snapshot_root,t["network"],"ref")
        fp=snapshot_fingerprint(folder);require(fp==REF["snapshot_sha256"][t["network"]],"ref snapshot mismatch")
        W=get_world(args.data_root,args.snapshot_root,t["network"])
        gap=audited_gap(W[0],W[1])
    n,z,g,*_=W
    a,b=t["a"],t["b"]
    pats=[];lo=[];hi=[];margins=None
    meta=dict(snapshot_sha256=fp,global_gap=gap,full_routes=int(g.counts["full"]),Q=int(z["q"].sum()))
    if t["group"]=="B":
        mode="win32"
        pats,lo,hi,mask,margins,actual=censor_task(W,t)
        meta.update(k=t["k"],released=mask,kept_windows=sum(mask),suppressed_windows=len(mask)-sum(mask),
            exact_markov_count_audit=[rat(v) for v in actual],
            old_deletion_only=t["old_by_k"][str(t["k"])],
            strict_suppression=True,upper_model="closed relaxation of m<k")
    elif t["mode"]=="anon_turn":
        mode="anon_turn"
        lo,hi,_,_=core.exact_markov_turns_and_windows(n,z["q"],z["oo"],z["ee"],z["w"],[])
    elif t["mode"] in ("win16","win32"):
        mode="win32"
        pats=core.select_blind_legal_windows_v2(n,g,z["q"],z["x"],a,b,K_max=32,max_h=5)
        if t["mode"]=="win16":pats=pats[:16]
        _,_,lo,hi=core.exact_markov_turns_and_windows(n,z["q"],z["oo"],z["ee"],z["w"],pats)
    else:
        mode="od_link"
    if mode=="anon_turn":
        meta["sensor_bounds"]=[[list(k),str(lo[k]),str(hi[k])] for k in sorted(lo)]
    else:
        meta["sensor_bounds"]=[[list(p),str(l),str(h)] for p,l,h in zip(pats,lo,hi)]
    return W,mode,pats,lo,hi,margins,meta


def run_task(args,t):
    if t["group"]=="A":
        return toy.A(t["index"])
    if t["group"]=="E":
        return toy.E(t["index"])
    W,mode,pats,lo,hi,margins,meta=problem_inputs(args,t)
    r=interval(W,t["a"],t["b"],mode,pats,lo,hi,margins,args.lp_time,args.witness_time)
    if t["group"]=="B":
        require(unrat(r["exact_lower_pp"])<=unrat(meta["old_deletion_only"]["upper"]),"new exact lower exceeds old superset upper")
    r.update(meta)
    r["status"]="completed"
    return r


def record_path(args,t):
    return Path(args.out)/"raw"/(t["id"]+".json")


def record_valid(r,t,ident):
    require(r["task"]==t and r["manifest_identity"]==ident,"record identity mismatch")
    return r["status"] in ("pass","completed")


def child(args):
    ident=args.identity
    t=BYID[args.job]
    st=time.monotonic()
    try:
        r=run_task(args,t)
    except Exception as e:
        traceback.print_exc()
        r=dict(status="error",error=repr(e))
    r.update(task=t,manifest_identity=ident,elapsed_s=time.monotonic()-st)
    atomic_json(record_path(args,t),r)
    print("[CHILD]",t["id"],r["status"],r.get("classification",""),flush=True)
    return 0 if r["status"] in ("pass","completed") else 2


def childcmd(args,extra):
    return [sys.executable,"-u",str(Path(__file__).resolve()),
            "--data-root",str(args.data_root),"--snapshot-root",str(args.snapshot_root),"--out",str(args.out),
            "--lp-time",str(args.lp_time),"--witness-time",str(args.witness_time),
            "--hard-seconds",str(args.hard_seconds),"--prep-hard-seconds",str(args.prep_hard_seconds)]+extra


def ensure_prep(args):
    path=Path(args.out)/"prep_winnipeg.json"
    if path.is_file():
        r=read(path)
        require(r["status"]=="gap_pass" and snapshot_fingerprint(snapshot_folder(args.out,"Winnipeg","gap_1e5_fixed"))==r["files"],"old prep invalid")
        return True
    p=Path(args.out)/"logs/prep_winnipeg.log";p.parent.mkdir(parents=True,exist_ok=True)
    try:
        with p.open("ab") as f:
            cp=subprocess.run(childcmd(args,["--prepare"]),stdout=f,stderr=subprocess.STDOUT,timeout=args.prep_hard_seconds)
        return cp.returncode==0 and path.is_file()
    except subprocess.TimeoutExpired:
        print("[PREP] hard timeout, C jobs blocked; see",p,flush=True)
        return False


def run_one(args,t,ident):
    p=record_path(args,t)
    if p.exists():
        r=read(p)
        if record_valid(r,t,ident) and not(args.retry_unresolved and r.get("classification")=="unresolved"):
            return r,True
    log=Path(args.out)/"logs"/(t["id"]+".log");log.parent.mkdir(parents=True,exist_ok=True)
    st=time.monotonic()
    # Remove only the known old task record before launching a retry, by moving to
    # a uniquely named history record. No ambiguous deletion or stale result reuse.
    if p.exists():
        hist=Path(args.out)/"history"/(t["id"]+"__"+str(time.time_ns())+".json")
        hist.parent.mkdir(parents=True,exist_ok=True);p.replace(hist)
    try:
        with log.open("ab") as f:
            cp=subprocess.run(childcmd(args,["--job",t["id"],"--identity",ident]),stdout=f,stderr=subprocess.STDOUT,timeout=args.hard_seconds)
        if p.is_file():
            r=read(p);record_valid(r,t,ident);return r,False
        error=dict(status="worker_failed",returncode=cp.returncode)
    except subprocess.TimeoutExpired:
        error=dict(status="hard_timeout")
    r=dict(error,task=t,manifest_identity=ident,elapsed_s=time.monotonic()-st)
    atomic_json(p,r);return r,False


def save_summary(args,ident):
    out=Path(args.out);rows=[];all_r=[]
    for t in JOBS:
        p=record_path(args,t)
        if not p.is_file():continue
        r=read(p);record_valid(r,t,ident);all_r.append(r)
        rows.append(dict(id=t["id"],group=t["group"],network=t.get("network",""),pair_id=t.get("pair_id",""),
            mode=t.get("mode",f"k{t['k']}" if t["group"]=="B" else ""),status=r["status"],
            classification=r.get("classification",""),lp_status=r.get("lp_status",""),
            lower_pp=r.get("lower_pp"),upper_pp=r.get("upper_pp"),lp_width_pp=r.get("lp_width_pp"),
            global_gap=r.get("global_gap",{}).get("relative_gap"),elapsed_s=r.get("elapsed_s"),
            kept_windows=r.get("kept_windows"),suppressed_windows=r.get("suppressed_windows")))
    sp=out/"summary";sp.mkdir(exist_ok=True,parents=True)
    fields=["id","group","network","pair_id","mode","status","classification","lp_status","lower_pp",
            "upper_pp","lp_width_pp","global_gap","elapsed_s","kept_windows","suppressed_windows"]
    with (sp/"tasks.csv").open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    # One cohort, 46 strict-open inherited from Stage9D plus 104 recalculated cases.
    drows=[dict(network=x["network"],pair_id=x["pair_id"],a=x["a"],b=x["b"],stratum=x["stratum"],
                provenance="prior_Stage9D_D1_hash_verified",classification="certified_open",
                lower_pp=float(unrat(x["lower"])),upper_pp=float(unrat(x["upper"]))) for x in REF["prior46"]]
    dr={r["task"]["id"]:r for r in all_r if r["task"]["group"]=="D"}
    for t in D:
        r=dr.get(t["id"],{})
        drows.append(dict(network=t["network"],pair_id=t["pair_id"],a=t["a"],b=t["b"],stratum=t["stratum"],
            provenance="Stage10.3_recheck",classification=r.get("classification","not_completed"),lower_pp=r.get("lower_pp"),upper_pp=r.get("upper_pp")))
    require(len(drows)==150 and len({(r["network"],r["pair_id"]) for r in drows})==150,"150 cohort duplicate")
    with (sp/"unified150.csv").open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.DictWriter(f,fieldnames=list(drows[0]));w.writeheader();w.writerows(drows)
    by_group={}
    for g in "ABCDE":
        rs=[r for r in all_r if r["task"]["group"]==g]
        by_group[g]=dict(planned=sum(t["group"]==g for t in JOBS),recorded=len(rs),
            statuses=dict(Counter(r["status"] for r in rs)),classifications=dict(Counter(r.get("classification","n/a") for r in rs)))
    # Nested feasible-set width audits. A lower certificate for a subset
    # cannot exceed an upper certificate for the superset. Floating endpoint
    # differences are merely diagnostics, not exact proof.
    verified={r["task"]["id"]:r for r in all_r if r["status"]=="completed"}
    violations=[];floating_warnings=[];nest_checks=0
    def nested(small,big):
        nonlocal nest_checks
        if small not in verified or big not in verified:return
        u,v=verified[small],verified[big];nest_checks+=1
        if unrat(u["exact_lower_pp"])>unrat(v["cert_upper_pp"]):
            violations.append(dict(subset=small,superset=big,reason="lower_gt_superset_upper"))
        if u.get("lp_width_pp") is not None and v.get("lp_width_pp") is not None and u["lp_width_pp"]>v["lp_width_pp"]+1e-5:
            floating_warnings.append(dict(subset=small,superset=big,subset_width=u["lp_width_pp"],superset_width=v["lp_width_pp"]))
    nested(B[0]["id"],B[1]["id"]);nested(B[1]["id"],B[2]["id"]);nested(B[0]["id"],B[2]["id"])
    for t in REF["neareq_win"]:
        base=f"C__{t['network']}__{t['pair_id']}__"
        for m in ("anon_turn","win16","win32"):nested(base+m,base+"od_link")
        nested(base+"win32",base+"win16")
        if base+"win16" in verified and base+"win32" in verified:
            if verified[base+"win16"]["sensor_bounds"]!=verified[base+"win32"]["sensor_bounds"][:16]:
                violations.append(dict(subset=base+"win32",superset=base+"win16",reason="window_prefix_mismatch"))
    result=dict(planned=133,recorded=len(rows),by_group=by_group,unified150=dict(Counter(r["classification"] for r in drows)),
        nested_certificate_checks=nest_checks,nested_certificate_violations=violations,nested_lp_warnings=floating_warnings,
        unresolved=sum(r.get("classification")=="unresolved" for r in all_r),
        failures=sum(r["status"] not in ("pass","completed") for r in all_r),
        lp_unresolved=sum(r.get("lp_status") not in (None,"optimal") for r in all_r),
        prep_gap_pass=(out/"prep_winnipeg.json").is_file())
    atomic_json(sp/"summary.json",result)
    return result


def replay_task(args,t,r):
    if t["group"] not in PRODUCTION_GROUPS:
        # Fast 14 tests are repeated rather than trusting saved status.
        require(run_task(args,t)["status"]=="pass","toy test replay")
        return
    W,mode,pats,lo,hi,margins,meta=problem_inputs(args,t)
    require(all(r.get(k)==v for k,v in meta.items()),"replayed observations/identity mismatch")
    verified=verify_upper(W,t["a"],t["b"],mode,pats,lo,hi,r["numerical"],r["upper_artifact"])
    require(verified==r["upper_dp_replayed"],"upper replay status mismatch")
    n,z,g,_,_,_,_,Q,_,rp,dsets,_=W
    ub=unrat(r["cert_upper_pp"]);require(ub==unrat(r["numerical"]["cert_upper_pp"]),"record upper mismatch")
    wi=r["lower_witness"];lb=F(0)
    if wi and wi.get("source")=="od_path_rational_fallback":
        require(mode=="od_link","wrong OD witness mode")
        lb=unrat(wi["proof"]["exact_lower_pp"])
        verify_exact_rational_witness_od_link(n,rp,Q,t["a"],t["b"],wi["artifact"],rat(lb),dag_edge_sets=dsets,q_int=z["q"],x_int=z["x"])
    elif wi is not None:
        prob=lower.make_problem(n,z,t["a"],t["b"],mode,pats)
        if margins:
            for j,bnd in margins.items():prob.bounds["win",j]=bnd
        p=lower.exact_check(prob,wi["positive_witness"]);q=lower.exact_check(prob,wi["negative_witness"])
        require(p>=0>=q,"replay lower signs")
        lb=p-q
        require(lb==unrat(wi["exact_lower_pp"]),"replay stored witness width mismatch")
    require(lb==unrat(r["exact_lower_pp"]) and classify(lb,ub)==r["classification"],"classification replay mismatch")


def verify_all(args,ident):
    checked=[];bad=[];skipped=[]
    for t in JOBS:
        p=record_path(args,t)
        if not p.is_file():continue
        r=read(p)
        try:
            if not record_valid(r,t,ident):
                skipped.append(t["id"]);continue
            replay_task(args,t,r);checked.append(t["id"])
            print("[VERIFIED]",t["id"],flush=True)
        except Exception as e:
            bad.append(dict(id=t["id"],error=repr(e)));print("[VERIFY ERROR]",bad[-1],flush=True)
    atomic_json(Path(args.out)/"summary/verification.json",dict(checked=checked,failed=bad,skipped_failed_records=skipped,
                all_133_verified=len(checked)==133 and not bad,missing=133-len(checked)-len(bad)-len(skipped)))
    return 0 if not bad else 2


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode",choices=["smoke","full","verify"],default="smoke")
    p.add_argument("--selftest",action="store_true")
    p.add_argument("--workers",type=int,choices=[1],default=1)
    p.add_argument("--out",default=str(ROOT/"outputs/stage10_3"))
    p.add_argument("--data-root",default="/mnt/New_research1/Dataset/TransportationNetworks")
    p.add_argument("--snapshot-root",default=str(ROOT/"outputs/stage9d_all"))
    p.add_argument("--lp-time",type=float,default=180.)
    p.add_argument("--witness-time",type=float,default=30.)
    p.add_argument("--hard-seconds",type=float,default=900.)
    p.add_argument("--prep-hard-seconds",type=float,default=2400.)
    p.add_argument("--resume",action="store_true")
    p.add_argument("--retry-unresolved",action="store_true")
    p.add_argument("--job",choices=BYID,help=argparse.SUPPRESS)
    p.add_argument("--identity",help=argparse.SUPPRESS)
    p.add_argument("--prepare",action="store_true",help=argparse.SUPPRESS)
    return p


def main():
    args=parser().parse_args()
    require(all(np.isfinite(v) and v>0 for v in (args.lp_time,args.witness_time,args.hard_seconds,args.prep_hard_seconds)),"invalid time budget")
    if args.selftest:
        for t in A+E:
            r=run_task(args,t);require(r["status"]=="pass","selftest failure")
            print("[PASS]",t["id"],flush=True)
        print("ALL 14 STAGE10.3 SELFTESTS PASS",flush=True)
        return 0
    if args.job:
        require(args.identity==read(Path(args.out)/"manifest.json")["identity"],"child manifest mismatch")
        return child(args)
    if args.prepare:
        prepared_world(args.data_root,args.out);return 0
    preflight(args)
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    lock=out/"RUNNING.lock"
    fd=os.open(str(lock),os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    with os.fdopen(fd,"w") as f:f.write(str(os.getpid())+"\n")
    try:
        ident=load_manifest(args)
        if args.mode=="verify":
            return verify_all(args,ident)
        jobs=[t for t in JOBS if args.mode=="full" or t["id"] in SMOKE]
        print(f"[PLAN] mode={args.mode} selected={len(jobs)} total=133 workers=1 lp_s/side={args.lp_time} witness_s/attempt={args.witness_time} hard_s/job={args.hard_seconds} no training epochs",flush=True)
        st=time.monotonic();prep_ok=None;tests_ok=True
        for i,t in enumerate(jobs,1):
            if t["group"] in PRODUCTION_GROUPS and not tests_ok:
                print("[STOP] Regression test failure; real-network runs not started.",flush=True);break
            if t["group"]=="C":
                if prep_ok is None:prep_ok=ensure_prep(args)
                if not prep_ok:
                    print("[BLOCKED]",t["id"],"gap prep failed; no valid result emitted",flush=True);continue
            r,reused=run_one(args,t,ident)
            if t["group"] in ("A","E") and r["status"]!="pass":tests_ok=False
            print(f"[{i}/{len(jobs)}] {t['id']} {r['status']} {r.get('classification','')} reused={reused} elapsed={r['elapsed_s']:.1f}s",flush=True)
            save_summary(args,ident)
        result=save_summary(args,ident)
        print("[DONE]",json.dumps(result,ensure_ascii=False),f"wall={time.monotonic()-st:.1f}s",flush=True)
        selected_done=sum(record_path(args,t).exists() and read(record_path(args,t))["status"] in ("pass","completed") for t in jobs)
        return 0 if selected_done==len(jobs) and tests_ok and not result["nested_certificate_violations"] else 2
    finally:
        lock.unlink(missing_ok=True)


if __name__=="__main__":
    sys.exit(main())
