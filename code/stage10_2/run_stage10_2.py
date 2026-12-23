"""PathRisk Stage10.2: fixed cumulative HiGHS timer, 8 frozen unfinished cases.
No change to path set, LP, solver options (except time_limit), pricing or initialization.
"""
from pathlib import Path
import argparse,sys,os,time,json,hashlib,traceback,subprocess,platform
from collections import Counter
for v in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","NUMEXPR_NUM_THREADS"):os.environ[v]="1"
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/"stage10"));sys.path.insert(0,str(ROOT/"stage10_1"))
import run_stage10 as s10
import run_stage10_1 as s101
REF=s10.read(HERE/"reference.json")
def tid(t): return "__".join((t["network"],t["pair_id"],t["observation"],t["method"]))
REFS={tid(r["task"]):r for r in REF["tasks"]}
TASKS=[r["task"] for r in REF["tasks"]]
SMOKE="Barcelona__s025__ANON_TURN__cg"
assert len(TASKS)==len(REFS)==8 and SMOKE in REFS

def preflight(args):
    import highspy
    if highspy.Highs().version()!=REF["highspy"]:
        raise RuntimeError(f"Use original highspy {REF['highspy']} for fair comparison")
    if not callable(getattr(highspy.Highs(),"getRunTime",None)):
        raise RuntimeError("Missing highspy getRunTime()")
    s10.snapshot_check(args.snapshot_root,["Barcelona"])
    for file,sha in s101.REF["stage10_code_sha256"].items():
        if s10.hashfile(ROOT/"stage10"/file)!=sha:raise RuntimeError("Stage10 code mismatch "+file)
    if s10.hashfile(ROOT/"stage10"/"targets.json")!=s101.REF["stage10_targets_sha256"]:
        raise RuntimeError("Stage10 targets mismatch")
    for file,sha in REF["stage10_1_code_sha256"].items():
        if s10.hashfile(ROOT/"stage10_1"/file)!=sha:raise RuntimeError("Stage10.1 code mismatch "+file)
    if s10.hashfile(ROOT/"stage10_1"/"reference.json")!=REF["stage10_1_reference_sha256"]:
        raise RuntimeError("Stage10.1 reference mismatch")
    old=Path(args.stage10_1_root)
    if s10.hashfile(old/"manifest.json")!=REF["stage10_1_manifest_sha256"]:
        raise RuntimeError("Stage10.1 original manifest mismatch")
    for key,r in REFS.items():
        if s10.hashfile(old/"raw"/(key+".json"))!=r["old_stage10_1_raw_sha256"]:
            raise RuntimeError("Stage10.1 raw mismatch: "+key)
        if r["task"] not in s10.read(old/"manifest.json")["tasks"]:
            raise RuntimeError("Task settings changed")
    print("[PREFLIGHT] All 8 original hashes, Stage9D/10/10.1 source and Barcelona snapshot verified",flush=True)
    print(f"[PREFLIGHT] HiGHS {highspy.Highs().version()} with cumulative-clock correction",flush=True)

def worker(args):
    from baselines import Obs
    from improved import cg_persistent
    from timer_fix import CorrectedMaster
    from stage9d_core import MARKOV_M
    t=s10.read(args.job);old=REFS[tid(t)]
    if t!=old["task"]:raise RuntimeError("Not the exact frozen Stage10.1 task")
    start=time.monotonic();net=t["network"];a,b=t["a"],t["b"];mode=t["observation"]
    result={"task":t,"network":net,"method":"cg","pair_id":t["pair_id"],"a":a,"b":b,
            "control":t["control"],"observation":mode}
    try:
        n,z,g,_,_,_,_,Q,w,rp,_,meta=s10.world(args,net)
        result.update(load_s=time.monotonic()-start,full_routes=int(g.counts["full"]),
            snapshot_sha256=s10.TARGETS["snapshot_sha256"][net]["snapshot.npz"])
        if result["snapshot_sha256"]!=old["snapshot_sha256"] or result["full_routes"]!=int(meta["full_dag_routes"]):
            raise RuntimeError("Frozen snapshot mismatch")
        tic=time.monotonic();patterns,lo,hi,_=s10.sensor(z,n,g,a,b,mode)
        result["sensor_s"]=time.monotonic()-tic
        result["patterns"]=[list(p) for p in patterns]
        result["sensor_lo_M"]=[str(v) for v in lo];result["sensor_hi_M"]=[str(v) for v in hi]
        hs=hashlib.sha256(json.dumps([result["patterns"],result["sensor_lo_M"],result["sensor_hi_M"]],
                                      separators=(",",":")).encode()).hexdigest()
        result["observations_sha256"]=hs
        if hs!=old["observations_sha256"] or hs!=old["old_pathrisk"]["observations_sha256"]:
            raise RuntimeError("Frozen observation mismatch")
        values=[(l+h)*.5/(MARKOV_M*(float(Q)/10000)) for l,h in zip(lo,hi)]
        obs=Obs(g,z["x"],w,Q,a,b,mode,patterns,values)
        rec=cg_persistent(obs,rp,n,t["limits"],master_factory=CorrectedMaster)
        result.update(rec)
        p=old["old_pathrisk"]
        result.update(old_pathrisk=p,old_stage10_baseline=old["old_stage10_baseline"],
            old_stage10_1_status=old["old_stage10_1_status"],old_stage10_1_wall_s=old["old_stage10_1_wall_s"],
            old_stage10_1_raw_sha256=old["old_stage10_1_raw_sha256"],same_observations=True,
            timer_policy="highs_cumulative_clock_plus_remaining_wall")
        history=rec["history"];budget=t["limits"]["cg_seconds"]
        # The only changed behavior is the clock allocation. Audit each solver call.
        formula_errors=[v["clock_budget_formula_error_s"] for v in history]
        return_codes=Counter(v["status"] for v in history)
        premature=sum(bool(v.get("early_time_limit",False)) for v in history)
        resets=sum(bool(v.get("clock_nonmonotonic",False)) for v in history)
        gaps_between=sum(history[i]["highs_clock_before_s"]+1e-6<history[i-1]["highs_clock_after_s"] for i in range(1,len(history)))
        result.update(clock_audit_pass=bool(history) and max(formula_errors,default=0)<=1e-8 and premature==0 and resets==0,
            max_clock_formula_error_s=max(formula_errors,default=0),premature_time_limit_calls=premature,
            clock_reset_calls=resets,clock_reset_between_calls=gaps_between,solver_status_counts=dict(return_codes),
            true_wall_budget_s=budget,wall_budget_overrun_s=max(0.,rec["wall_s"]-budget),
            used_wall_budget_fraction=rec["wall_s"]/budget)
        if rec["status"]=="optimal":
            delta=max(abs(rec[k]-p[k]) for k in ("lp_lo_pp","lp_hi_pp"))
            result.update(max_endpoint_diff_pp=delta,agreed_1e_5_pp=delta<=1e-5,
                new_over_stage10_pathrisk_s=rec["wall_s"]/p["wall_s"],
                optimal_within_600s=rec["wall_s"]<=budget,
                optimal_within_600s_plus_2s_grace=rec["wall_s"]<=budget+2.0)
        result["process_wall_s"]=time.monotonic()-start
        result["peak_rss_mb"]=s10.rss_mb()
    except Exception as e:
        traceback.print_exc()
        result.update(status="exception",error=repr(e),process_wall_s=time.monotonic()-start,peak_rss_mb=s10.rss_mb())
    s10.write(args.result,result)
    print(f"[WORKER] {tid(t)} {result['status']} wall={result.get('wall_s',0):.3f}s clock_audit={result.get('clock_audit_pass')}",flush=True)

def run_job(t,args):
    key=tid(t);out=Path(args.out)
    job=out/"jobs"/(key+".json");res=out/"raw"/(key+".json");log=out/"logs"/(key+".log")
    for p in (job,res,log):p.parent.mkdir(exist_ok=True,parents=True)
    if args.resume and res.is_file():
        prev=s10.read(res)
        if prev.get("task")==t and prev["status"] not in ("exception","worker_failed","hard_timeout"):
            return prev,True
    s10.write(job,t)
    if res.exists():res.unlink()
    tic=time.monotonic()
    command=[sys.executable,str(Path(__file__).resolve()),"--worker","--job",str(job),"--result",str(res),
             "--data-root",args.data_root,"--snapshot-root",args.snapshot_root]
    try:
        with log.open("w",encoding="utf-8") as f:
            p=subprocess.run(command,stdout=f,stderr=subprocess.STDOUT,timeout=t["limits"]["hard_seconds"],cwd=str(ROOT))
        if not res.is_file():s10.write(res,{"task":t,"status":"worker_failed","returncode":p.returncode,
            "subprocess_wall_s":time.monotonic()-tic})
    except subprocess.TimeoutExpired:
        s10.write(res,{"task":t,"status":"hard_timeout","subprocess_wall_s":time.monotonic()-tic})
    return s10.read(res),False

def summarize(out,mode):
    rows=[];statuses=Counter();newoptimal=0;clock_bad=0;disagree=0;success240=0;success600=0
    for t in TASKS:
        f=Path(out)/"raw"/(tid(t)+".json")
        if not f.is_file():continue
        r=s10.read(f);o=REFS[tid(t)];statuses[r["status"]]+=1
        row={k:v for k,v in t.items() if k!="limits"}
        row.update({k:v for k,v in r.items() if not isinstance(v,(list,dict))})
        row["old_stage10_1_status"]=o["old_stage10_1_status"]
        row["old_stage10_1_wall_s"]=o["old_stage10_1_wall_s"]
        row["pathrisk_wall_s"]=o["old_pathrisk"]["wall_s"]
        row["pathrisk_lp_lo_pp"]=o["old_pathrisk"]["lp_lo_pp"];row["pathrisk_lp_hi_pp"]=o["old_pathrisk"]["lp_hi_pp"]
        row["phase1_status"]=r.get("phase1",{}).get("status")
        for side in ("min_side","max_side"):
            for k in ("status","iterations","rmp_endpoint_pp","corrected_dual_endpoint_pp","numerical_gap_pp","min_reduced_cost","independent_eq_scaled"):
                row[side+"_"+k]=r.get(side,{}).get(k)
        rows.append(row)
        clock_bad+=int(r.get("clock_audit_pass") is not True)
        disagree+=int(r.get("agreed_1e_5_pp") is False)
        if r["status"]=="optimal":
            newoptimal+=1
            success240+=int(r.get("finished_within_240s",False))
            success600+=int(r.get("optimal_within_600s",False))
    base=Path(out)/"summary"
    s10.csv_out(base/"cg_timer_corrected.csv",rows)
    summary={"mode":mode,"planned":8,"recorded":len(rows),"status_counts":dict(statuses),
        "new_optimal":newoptimal,"optimal_within_240s":success240,"optimal_within_600s":success600,
        "clock_audit_fail_or_missing":clock_bad,"endpoint_disagreements":disagree,
        "premature_solver_time_limit_calls":sum(row.get("premature_time_limit_calls",0) for row in rows)}
    s10.write(base/"summary.json",summary);return summary

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--mode",choices=("smoke","full"),default="smoke")
    p.add_argument("--out",default=str(ROOT/"outputs"/"stage10_2"))
    p.add_argument("--stage10-1-root",default=str(ROOT/"outputs"/"stage10_1"))
    p.add_argument("--snapshot-root",default=str(ROOT/"outputs"/"stage9d_all"))
    p.add_argument("--data-root",default="/mnt/New_research1/Dataset/TransportationNetworks")
    p.add_argument("--resume",action="store_true")
    p.add_argument("--worker",action="store_true");p.add_argument("--job");p.add_argument("--result")
    args=p.parse_args()
    for k in ("out","stage10_1_root","snapshot_root","data_root"):setattr(args,k,str(Path(getattr(args,k)).resolve()))
    if args.worker:worker(args);return
    preflight(args)
    import scipy,numpy,highspy
    manifest={"tasks":TASKS,"worker_count":1,"timer_policy":"highs_cumulative_clock_plus_remaining_wall",
        "python":sys.version,"platform":platform.platform(),"numpy":numpy.__version__,"scipy":scipy.__version__,
        "highspy":highspy.Highs().version(),"code_sha256":{f.name:s10.hashfile(f) for f in HERE.glob("*.py")},
        "reference_sha256":s10.hashfile(HERE/"reference.json"),"snapshot_root":args.snapshot_root,
        "stage10_1_root":args.stage10_1_root,"data_root":args.data_root}
    out=Path(args.out);out.mkdir(exist_ok=True,parents=True);mp=out/"manifest.json"
    if mp.exists() and s10.read(mp)!=manifest:raise RuntimeError("Manifest mismatch; use a new out directory")
    s10.write(mp,manifest)
    jobs=TASKS if args.mode=="full" else [REFS[SMOKE]["task"]]
    print(f"[PLAN] mode={args.mode} selected={len(jobs)} full_jobs=8 wall_budget_s/job=600 hard_limit_s/job=1000 workers=1 no training epochs",flush=True)
    start=time.monotonic()
    for i,t in enumerate(jobs,1):
        r,reused=run_job(t,args)
        print(f"[{i}/{len(jobs)}] {tid(t)} {r['status']} clock_audit={r.get('clock_audit_pass')} reused={reused} elapsed={time.monotonic()-start:.1f}s",flush=True)
    summary=summarize(out,args.mode)
    print(f"[DONE] recorded={summary['recorded']}/8 optimal={summary['new_optimal']} clock_bad={summary['clock_audit_fail_or_missing']} endpoint_disagreements={summary['endpoint_disagreements']} elapsed={time.monotonic()-start:.1f}s",flush=True)
if __name__=="__main__":main()
