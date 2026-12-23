"""Stage10.1 runner: 12 Barcelona persistent CG + 8 Winnipeg explicit + 3 MEUE.
Smoke/full share one immutable manifest; successful smoke jobs are reused.
"""
from pathlib import Path
import argparse,sys,os,time,json,hashlib,subprocess,traceback,platform
from collections import Counter
from concurrent.futures import ThreadPoolExecutor,as_completed
for var in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"): os.environ[var]="1"
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
sys.path.insert(0,str(ROOT/"stage10"));sys.path.insert(0,str(ROOT))
import run_stage10 as s10
REF=s10.read(HERE/"reference.json")
DEFAULTS={"max_paths":500000,"max_nnz":24000000,"build_seconds":180.0,
          "lp_seconds":300.0,"cg_seconds":600.0,"cg_iterations":200,"cg_max_cols":180000,
          "cg_max_nnz":24000000,"meue_seconds":600.0,"meue_iterations":6000,
          "meue_link_tol_pp":1e-6,"old_meue_link_tol_pp":1e-4,"hard_seconds":1000.0}
def tid(t):
    return "__".join((t["network"],t.get("pair_id","global"),t.get("observation","OD_LINK"),t["method"]))
REFS={tid(t):t for t in REF["cases"]+REF["meue"]}
SMOKE={"Barcelona__s006__WIN32__cg","Winnipeg__s007__OD_LINK__explicit","Anaheim__global__OD_LINK__meue"}

def preflight(args):
    import highspy
    s10.snapshot_check(args.snapshot_root,["Anaheim","Winnipeg","Barcelona"])
    for file,digest in REF["stage10_code_sha256"].items():
        if s10.hashfile(ROOT/"stage10"/file)!=digest: raise RuntimeError(f"Stage10 code changed: {file}")
    if s10.hashfile(ROOT/"stage10"/"targets.json")!=REF["stage10_targets_sha256"]:
        raise RuntimeError("Stage10 target manifest changed")
    old=Path(args.stage10_root)
    mf=old/"manifest.json"
    if mf.is_file():
        if s10.hashfile(mf)!=REF["stage10_manifest_sha256"]:
            raise RuntimeError("Original Stage10 manifest mismatch")
        # Verify every selected previous raw JSON against the included reference.
        for r in REF["cases"]:
            for method,oldref in (("pathrisk",r["old_pathrisk"]),(r["method"],r["old_baseline"])):
                name=tid(r|{"method":method}); pp=old/"raw"/(name+".json")
                if s10.hashfile(pp)!=oldref["_raw_sha256"]:raise RuntimeError(f"Old raw mismatch: {name}")
        for r in REF["meue"]:
            pp=old/"raw"/(tid(r)+".json")
            if s10.hashfile(pp)!=r["old_meue"]["_raw_sha256"]:raise RuntimeError(f"Old MEUE mismatch: {pp}")
        print("[PREFLIGHT] Stage10 original manifest and all selected raw records match",flush=True)
    else:
        print("[PREFLIGHT] Stage10 full outputs not present here; using bundled verified reference ledger",flush=True)
    print("[PREFLIGHT] highspy",highspy.Highs().version(),flush=True)

def worker(args):
    from improved import cg_persistent,VectorEntropy
    from baselines import Obs,explicit,Entropy
    from stage9d_core import MARKOV_M,exact_markov_coexposure_pp
    import numpy as np
    task=s10.read(args.job); old=REFS[tid(task)]; limits=task["limits"]
    net=task["network"];method=task["method"];start=time.monotonic()
    result={"task":task,"network":net,"method":method}
    try:
        n,z,g,cd,sd,S,_,Q,w,rp,_,meta=s10.world(args,net)
        result.update(load_s=time.monotonic()-start,full_routes=int(g.counts["full"]),
            snapshot_sha256=s10.TARGETS["snapshot_sha256"][net]["snapshot.npz"])
        if result["full_routes"]!=int(meta["full_dag_routes"]):raise ValueError("Route count mismatch")
        if method=="meue":
            oldfit=old["old_meue"]
            if result["snapshot_sha256"]!=oldfit["snapshot_sha256"]:raise ValueError("MEUE snapshot mismatch")
            model=VectorEntropy(g,z["x"],w,Q)
            nominal=np.asarray(oldfit["nominal_link_fraction"],dtype=float)
            if nominal.shape!=model.x.shape or np.max(np.abs(nominal-model.x),initial=0)>1e-13:
                raise ValueError("MEUE nominal link mismatch")
            init_lambda=np.asarray(oldfit["lambda"],dtype=float)
            init_res=float(np.max(np.abs(Entropy.evaluate(model,init_lambda)[1]),initial=0))*100
            if abs(init_res-oldfit["best_link_max_abs_pp"])>1e-8:raise ValueError("Old lambda residual mismatch")
            rec,lam=model.fit_warm(limits,init_lambda)
            result.update(rec)
            result.update(old_link_residual_pp=oldfit["best_link_max_abs_pp"],
                          old_solver_success=oldfit["solver_success"],old_wall_s=oldfit["wall_s"],
                          old_dual_objective=oldfit["dual_objective"],old_raw_sha256=oldfit["_raw_sha256"])
            points=[]
            if lam is not None:
                t0=time.monotonic()
                for p in oldfit["points"]:
                    a,b=int(p["a"]),int(p["b"])
                    v=float(model.risk(lam,a,b));mark=float(exact_markov_coexposure_pp(
                        n,z["q"],z["oo"],z["ee"],z["d"],z["w"],a,b))
                    if abs(mark-p["markov_pp"])>1e-8:raise ValueError("Markov point mismatch")
                    L,U=p["interval_lo_pp"],p["interval_hi_pp"]
                    points.append({"network":net,"pair_id":p["pair_id"],"control":p["control"],
                         "a":a,"b":b,"markov_pp":mark,"old_meue_pp":p["meue_pp"],"meue_pp":v,
                         "absolute_point_change_pp":abs(v-p["meue_pp"]),"fit_status":result["status"],
                         "interval_lo_pp":L,"interval_hi_pp":U,"interval_width_pp":U-L,
                         "meue_outside_interval_pp":max(0.,L-v,v-U),
                         "meue_worst_case_abs_error_pp":max(abs(v-L),abs(v-U)),
                         "old_meue_worst_case_abs_error_pp":p["meue_worst_case_abs_error_pp"],
                         "markov_worst_case_abs_error_pp":p["markov_worst_case_abs_error_pp"]})
                val,grad,pred,H=Entropy.evaluate(model,lam)
                result.update(lambda_selected=lam.tolist(),predicted_link_fraction=pred.tolist(),
                              nominal_link_fraction=model.x.tolist(),point_eval_s=time.monotonic()-t0)
            result["points"]=points
        else:
            a,b=task["a"],task["b"];mode=task["observation"]
            result.update(pair_id=task["pair_id"],a=a,b=b,control=task["control"],observation=mode)
            t0=time.monotonic();patterns,lo,hi,extra=s10.sensor(z,n,g,a,b,mode)
            result["sensor_s"]=time.monotonic()-t0
            result["patterns"]=[list(p) for p in patterns];result["sensor_lo_M"]=[str(v) for v in lo];result["sensor_hi_M"]=[str(v) for v in hi]
            hs=hashlib.sha256(json.dumps([result["patterns"],result["sensor_lo_M"],result["sensor_hi_M"]],
                                      separators=(",",":")).encode()).hexdigest()
            result["observations_sha256"]=hs
            p=old["old_pathrisk"];base=old["old_baseline"]
            if hs!=p["observations_sha256"] or hs!=base["observations_sha256"]:
                raise ValueError("Frozen observation hash mismatch")
            values=[(l+h)*.5/(MARKOV_M*(float(Q)/10000)) for l,h in zip(lo,hi)]
            obs=Obs(g,z["x"],w,Q,a,b,mode,patterns,values)
            if method=="cg":rec=cg_persistent(obs,rp,n,limits)
            else:rec=explicit(obs,limits)
            result.update(rec)
            result.update(old_pathrisk=p,old_baseline=base,same_observations=True)
            if rec["status"]=="optimal":
                delta=max(abs(rec[k]-p[k]) for k in ("lp_lo_pp","lp_hi_pp"))
                result.update(max_endpoint_diff_pp=delta,agreed_1e_5_pp=delta<=1e-5,
                    new_over_stage10_pathrisk_s=rec["wall_s"]/p["wall_s"])
                if base["status"]=="optimal":
                    result["old_over_new_baseline_s"]=base["wall_s"]/rec["wall_s"]
            if method=="cg":
                result["stage10_original_budget_seconds"]=240.
        result["process_wall_s"]=time.monotonic()-start;result["peak_rss_mb"]=s10.rss_mb()
    except Exception as e:
        traceback.print_exc()
        result.update(status="exception",error=repr(e),process_wall_s=time.monotonic()-start,peak_rss_mb=s10.rss_mb())
    s10.write(args.result,result)
    print(f"[WORKER] {tid(task)} {result['status']} {result.get('wall_s',0):.3f}s",flush=True)

def run_job(task,args):
    key=tid(task);out=Path(args.out);job=out/"jobs"/(key+".json");res=out/"raw"/(key+".json");log=out/"logs"/(key+".log")
    for p in (job,res,log):p.parent.mkdir(parents=True,exist_ok=True)
    if args.resume and res.is_file():
        old=s10.read(res)
        if old.get("task")==task and old["status"] not in ("exception","worker_failed","hard_timeout"):
            return key,old["status"],True
    s10.write(job,task)
    if res.exists():res.unlink()
    t0=time.monotonic()
    command=[sys.executable,str(Path(__file__).resolve()),"--worker","--job",str(job),"--result",str(res),
             "--data-root",args.data_root,"--snapshot-root",args.snapshot_root]
    try:
        with log.open("w",encoding="utf-8") as f:
            p=subprocess.run(command,stdout=f,stderr=subprocess.STDOUT,timeout=task["limits"]["hard_seconds"],cwd=str(ROOT))
        if not res.is_file():
            s10.write(res,{"task":task,"network":task["network"],"method":task["method"],
                "status":"worker_failed","returncode":p.returncode,"subprocess_wall_s":time.monotonic()-t0})
    except subprocess.TimeoutExpired:
        s10.write(res,{"task":task,"network":task["network"],"method":task["method"],
                "status":"hard_timeout","subprocess_wall_s":time.monotonic()-t0})
    return key,s10.read(res)["status"],False

def summarize(tasks,out,mode):
    iv=[];fit=[];points=[];stats=Counter();disagreements=0;completed=0
    for t in tasks:
        p=Path(out)/"raw"/(tid(t)+".json")
        if not p.is_file():continue
        r=s10.read(p);old=REFS[tid(t)]
        completed+=1;stats[(t["method"],r["status"])]+=1
        row={k:v for k,v in t.items() if k!="limits"}
        row.update({k:v for k,v in r.items() if not isinstance(v,(list,dict))})
        if t["method"]=="meue":
            fit.append(row);points.extend(r.get("points",[]))
        else:
            for tag,k in (("stage10_baseline","old_baseline"),("stage10_pathrisk","old_pathrisk")):
                row.update({tag+"_"+k2:v for k2,v in old[k].items() if not isinstance(v,(list,dict))})
            row["phase1_status"]=r.get("phase1",{}).get("status")
            for side in ("min_side","max_side"):
                for k in ("status","iterations","numerical_gap_pp","min_reduced_cost","independent_eq_scaled","rmp_endpoint_pp","corrected_dual_endpoint_pp"):
                    row[side+"_"+k]=r.get(side,{}).get(k)
            iv.append(row)
            if r.get("agreed_1e_5_pp") is False:disagreements+=1
    base=Path(out)/"summary"
    s10.csv_out(base/"interval_results.csv",iv);s10.csv_out(base/"meue_fits.csv",fit);s10.csv_out(base/"meue_points.csv",points)
    summary={"full_planned_tasks":len(tasks),"recorded_tasks":completed,"mode":mode,
        "status_counts":[{"method":m,"status":s,"count":v} for (m,s),v in sorted(stats.items())],
        "endpoint_disagreements":disagreements,"point_records":len(points),
        "cg_optimal_within_original_240s":sum(r["method"]=="cg" and r.get("finished_within_240s",False) for r in iv)}
    s10.write(base/"summary.json",summary)
    return summary

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--mode",choices=("smoke","full"),default="smoke")
    p.add_argument("--out",default=str(ROOT/"outputs"/"stage10_1"))
    p.add_argument("--stage10-root",default=str(ROOT/"outputs"/"stage10_full"))
    p.add_argument("--snapshot-root",default=str(ROOT/"outputs"/"stage9d_all"))
    p.add_argument("--data-root",default="/mnt/New_research1/Dataset/TransportationNetworks")
    p.add_argument("--workers",type=int,default=1);p.add_argument("--resume",action="store_true")
    p.add_argument("--worker",action="store_true");p.add_argument("--job");p.add_argument("--result")
    for k,v in DEFAULTS.items():p.add_argument("--"+k.replace("_","-"),type=type(v),default=v)
    args=p.parse_args()
    for k in ("out","stage10_root","snapshot_root","data_root"):setattr(args,k,str(Path(getattr(args,k)).resolve()))
    if args.worker:worker(args);return
    if args.workers not in (1,2):p.error("workers must be 1 or 2; explicit LP needs substantial memory")
    limits={k:getattr(args,k) for k in DEFAULTS}
    if any(v<=0 for v in limits.values()):p.error("positive budgets required")
    if limits["hard_seconds"]<=max(limits["cg_seconds"],limits["meue_seconds"],
                                  limits["build_seconds"]+2*limits["lp_seconds"]):
        p.error("hard timeout must exceed individual method budgets")
    preflight(args)
    tasks=[{k:v for k,v in r.items() if k not in ("old_pathrisk","old_baseline","old_meue")}|{"limits":limits}
           for r in REF["cases"]+REF["meue"]]
    assert len(tasks)==23 and len(set(map(tid,tasks)))==23
    import scipy,numpy,highspy
    manifest={"tasks":tasks,"limits":limits,"workers":args.workers,"python":sys.version,"platform":platform.platform(),
        "numpy":numpy.__version__,"scipy":scipy.__version__,"highspy":highspy.Highs().version(),
        "reference_sha256":s10.hashfile(HERE/"reference.json"),
        "code_sha256":{f.name:s10.hashfile(f) for f in HERE.glob("*.py")},
        "snapshot_root":args.snapshot_root,"data_root":args.data_root}
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True);mp=out/"manifest.json"
    if mp.exists() and s10.read(mp)!=manifest:
        raise RuntimeError("Manifest differs: use a NEW --out; do not mix runs")
    s10.write(mp,manifest)
    jobs=tasks if args.mode=="full" else [t for t in tasks if tid(t) in SMOKE]
    print(f"[PLAN] mode={args.mode} selected_jobs={len(jobs)} full_jobs=23 CG=12 EXPLICIT=8 MEUE=3 point_predictions=29 workers={args.workers} no training epochs",flush=True)
    st=time.monotonic()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        pending=[pool.submit(run_job,t,args) for t in jobs]
        for i,f in enumerate(as_completed(pending),1):
            key,status,reused=f.result()
            print(f"[{i}/{len(jobs)}] {key} {status} reused={reused} elapsed={time.monotonic()-st:.1f}s",flush=True)
    summary=summarize(tasks,out,args.mode)
    print(f"[DONE] recorded={summary['recorded_tasks']}/23 endpoint_disagreements={summary['endpoint_disagreements']} elapsed={time.monotonic()-st:.1f}s",flush=True)
if __name__=="__main__":main()
