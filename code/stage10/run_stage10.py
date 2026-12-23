"""Stage10 orchestration. Unzip into existing pathrisk_stage9d root.
All algorithms have isolated subprocesses and identical snapshot fingerprints.
"""
from pathlib import Path
import argparse, csv, hashlib, json, os, platform, subprocess, sys, time, traceback
from concurrent.futures import ThreadPoolExecutor, as_completed

# Force the same LP/BLAS threads before importing scipy/Stage9D.
for var in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[var]="1"
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT))
TARGETS=json.loads((HERE/"targets.json").read_text(encoding="utf-8-sig"))
MODES=("OD_LINK","ANON_TURN","WIN32")
METHODS=("pathrisk","explicit","cg")
DEFAULTS={"max_paths":500000,"max_nnz":12000000,"build_seconds":90.0,
          "lp_seconds":90.0,"cg_seconds":240.0,"cg_iterations":100,"cg_max_cols":180000,
          "meue_seconds":240.0,"meue_iterations":1500,"meue_link_tol_pp":1e-4,
          "hard_seconds":420.0}
def read(p):
    return json.loads(Path(p).read_text(encoding="utf-8-sig"))
def write(p,data):
    p=Path(p); p.parent.mkdir(exist_ok=True,parents=True)
    tmp=p.with_suffix(p.suffix+".tmp")
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
    tmp.replace(p)
def hashfile(p):
    h=hashlib.sha256()
    with open(p,"rb") as f:
        for b in iter(lambda:f.read(1<<20),b""): h.update(b)
    return h.hexdigest()
def snapshot_check(snapshot_root,nets):
    for net in nets:
        for name,sha in TARGETS["snapshot_sha256"][net].items():
            p=Path(snapshot_root)/"snapshots"/"ref"/net/"interior"/name
            if not p.is_file(): raise FileNotFoundError(p)
            if hashfile(p)!=sha: raise RuntimeError(f"Frozen snapshot hash mismatch: {p}")
    mismatches=[]
    for name,sha in TARGETS["source_sha256"].items():
        p=ROOT/name
        if not p.exists() or hashfile(p)!=sha: mismatches.append(name)
    if mismatches: raise RuntimeError("Stage9D source hash mismatch or missing: "+", ".join(mismatches))

def rss_mb():
    try:
        import resource
        value=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return value/(1024**2 if sys.platform=="darwin" else 1024)
    except (ImportError,AttributeError): return None

def world(args,net):
    from run_stage9d import load_world_cache_9d
    return load_world_cache_9d(args.data_root,args.snapshot_root,net,"ref","interior",audit_paths=True)

def sensor(z,n,g,a,b,mode):
    from stage9d_core import exact_markov_turns_and_windows,select_blind_legal_windows_v2,MARKOV_M
    if mode=="OD_LINK": return [],[],[],{}
    pats=select_blind_legal_windows_v2(n,g,z["q"],z["x"],a,b,K_max=32,max_h=5) if mode=="WIN32" else []
    tl,th,wl,wh=exact_markov_turns_and_windows(n,z["q"],z["oo"],z["ee"],z["w"],pats)
    if mode=="ANON_TURN":
        pats=sorted(tl)
        return pats,[tl[p] for p in pats],[th[p] for p in pats],{"turn_lo":tl,"turn_hi":th}
    return pats,wl,wh,{}

def worker(args):
    from baselines import Obs, explicit, cg, Entropy
    import numpy as np
    from stage9d_core import (solve_and_certify_general_window, solve_and_certify_general_turn,
                              exact_markov_coexposure_pp, MARKOV_M)
    from precision import unrat
    from fractions import Fraction
    task=read(args.job); start=time.monotonic()
    net=task["network"]; method=task["method"]; limits=task["limits"]
    result={"task":task,"network":net,"method":method}
    try:
        n,z,g,c_dim,sh_dim,S_dim,_,Q,w,rp,_,meta=world(args,net)
        result["load_s"]=time.monotonic()-start
        result["full_routes"]=int(g.counts["full"])
        if result["full_routes"]!=int(meta["full_dag_routes"]):
            raise ValueError("Frozen DAG route count mismatch")
        result["snapshot_sha256"]=TARGETS["snapshot_sha256"][net]["snapshot.npz"]
        if method=="meue":
            entropy=Entropy(g,z["x"],w,Q)
            rec,lam=entropy.fit(limits)
            result.update(rec)
            points=[]
            if lam is not None:
                eval_start=time.monotonic()
                for p in task["point_targets"]:
                    a,b=int(p["a"]),int(p["b"])
                    r_meue=entropy.risk(lam,a,b)
                    r_mk=exact_markov_coexposure_pp(n,z["q"],z["oo"],z["ee"],z["d"],z["w"],a,b)
                    points.append(p|{"meue_pp":r_meue,"markov_pp":float(r_mk),
                        "meue_minus_markov_pp":r_meue-float(r_mk),"fit_status":rec["status"]})
                result["point_eval_s"]=time.monotonic()-eval_start
                # Save lambda and link residual for independent numerical reproduction.
                value,grad,pred,H=entropy.evaluate(lam)
                result["lambda"]=lam.tolist()
                result["predicted_link_fraction"]=pred.tolist()
                result["nominal_link_fraction"]=entropy.x.tolist()
            result["points"]=points
        else:
            a,b=int(task["a"]),int(task["b"]); mode=task["observation"]
            result.update(pair_id=task["pair_id"],observation=mode,a=a,b=b,control=task["control"])
            ts=time.monotonic()
            patterns,lo,hi,extra=sensor(z,n,g,a,b,mode)
            result["sensor_s"]=time.monotonic()-ts
            result["patterns"]=[list(p) for p in patterns]
            result["sensor_lo_M"]=[str(v) for v in lo]; result["sensor_hi_M"]=[str(v) for v in hi]
            result["observations_sha256"]=hashlib.sha256(json.dumps([result["patterns"],
                result["sensor_lo_M"],result["sensor_hi_M"]],separators=(",",":")).encode()).hexdigest()
            # Match Stage9D zero-noise midpoint numerical LP, not wider exact sandwich cert.
            values=[(l+h)*0.5/(MARKOV_M*(float(Q)/10000.0)) for l,h in zip(lo,hi)]
            obs=Obs(g,z["x"],w,Q,a,b,mode,patterns,values)
            if method=="explicit":
                result.update(explicit(obs,limits))
            elif method=="cg":
                result.update(cg(obs,rp,n,limits))
            else:
                t=time.monotonic()
                if mode=="ANON_TURN":
                    rec,art=solve_and_certify_general_turn(n,g,z["x"],w,c_dim,sh_dim,S_dim,Q,a,b,
                        extra["turn_lo"],extra["turn_hi"],threshold=Fraction(1,100000),time_limit=limits["lp_seconds"])
                else:
                    # Unified product DAG with zero or 32 window observations. No witness overhead
                    # for this like-for-like interval engine benchmark.
                    rec,art=solve_and_certify_general_window(n,g,z["x"],w,c_dim,sh_dim,S_dim,Q,a,b,
                        patterns,lo,hi,threshold=Fraction(1,100000),time_limit=limits["lp_seconds"])
                result.update(rec)
                result["wall_s"]=time.monotonic()-t
                result["certificate_upper_pp_numeric"]=float(unrat(rec["cert_upper_pp"]))
                result["certificate_artifact"]=art
                result["lp_engine_plus_cert_s"]=result["wall_s"]
                if "build_s" in rec and "lp_s" in rec:
                    result["lp_engine_only_s"]=rec["build_s"]+rec["lp_s"]
        result["process_wall_s"]=time.monotonic()-start
        result["peak_rss_mb"]=rss_mb()
    except Exception as ex:
        traceback.print_exc()
        result.update(status="exception",error=repr(ex),peak_rss_mb=rss_mb(),
                      process_wall_s=time.monotonic()-start)
    write(args.result,result)
    print(f"[WORKER] {net} {method} {result.get('pair_id','')} {result.get('observation','')} {result.get('status')}",flush=True)

def task_id(task):
    return "__".join([task["network"],task.get("pair_id","global"),task.get("observation","OD_LINK"),task["method"]])

def run_job(task,args):
    jid=task_id(task); out=Path(args.out)
    job=out/"jobs"/f"{jid}.json"; result=out/"raw"/f"{jid}.json"; log=out/"logs"/f"{jid}.log"
    job.parent.mkdir(parents=True,exist_ok=True); result.parent.mkdir(parents=True,exist_ok=True); log.parent.mkdir(parents=True,exist_ok=True)
    if result.is_file() and args.resume:
        old=read(result)
        if old.get("task")==task and old.get("status") not in ("exception","worker_failed","hard_timeout"):
            return jid,old["status"]
    write(job,task)
    # Prevent a stale result from a prior non-resumed run being mistaken for new output.
    if result.exists(): result.unlink()
    command=[sys.executable,str(Path(__file__).resolve()),"--worker","--job",str(job),"--result",str(result),
             "--data-root",args.data_root,"--snapshot-root",args.snapshot_root]
    tic=time.monotonic()
    try:
        with log.open("w",encoding="utf-8") as f:
            p=subprocess.run(command,stdout=f,stderr=subprocess.STDOUT,timeout=task["limits"]["hard_seconds"],cwd=str(ROOT))
        if not result.exists():
            write(result,{"task":task,"network":task["network"],"method":task["method"],
                          "status":"worker_failed","returncode":p.returncode,"subprocess_wall_s":time.monotonic()-tic})
    except subprocess.TimeoutExpired:
        write(result,{"task":task,"network":task["network"],"method":task["method"],
                      "status":"hard_timeout","subprocess_wall_s":time.monotonic()-tic})
    return jid,read(result)["status"]

def csv_out(path,rows):
    keys=list(dict.fromkeys(key for r in rows for key in r))
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)

def summarize(tasks,out):
    from collections import Counter
    interval=[]; points=[]; fits=[]; index={}
    statuses=Counter()
    for task in tasks:
        p=Path(out)/"raw"/f"{task_id(task)}.json"
        if not p.exists(): continue
        r=read(p); statuses[(task["method"],r["status"])]+=1
        if task["method"]=="meue":
            fits.append({k:v for k,v in r.items() if not isinstance(v,(dict,list))})
            points.extend(r.get("points",[]))
        else:
            row={k:v for k,v in task.items() if k not in ("limits","point_targets")}
            row.update({k:v for k,v in r.items() if not isinstance(v,(dict,list))})
            row["phase1_status"]=r.get("phase1",{}).get("status")
            for side in ("min_side","max_side"):
                ss=r.get(side,{})
                for k in ("status","iterations","numerical_gap_pp","rmp_endpoint_pp","corrected_dual_endpoint_pp"):
                    row[f"{side}_{k}"]=ss.get(k)
            interval.append(row); index[task["network"],task["pair_id"],task["observation"],task["method"]]=row
    comparisons=[]; disagreement=0
    for net,pid,obs,m in index:
        if m!="pathrisk": continue
        base=index[net,pid,obs,m]
        for algorithm in ("explicit","cg"):
            other=index.get((net,pid,obs,algorithm))
            if other is None: continue
            row={"network":net,"pair_id":pid,"observation":obs,"baseline":algorithm,"control":base["control"],
                 "pathrisk_status":base["status"],"baseline_status":other["status"]}
            if base.get("observations_sha256") and other.get("observations_sha256"):
                row["same_observations"]=base["observations_sha256"]==other["observations_sha256"]
            if all(v.get("status")=="optimal" for v in (base,other)):
                delta=max(abs(float(base[k])-float(other[k])) for k in ("lp_lo_pp","lp_hi_pp"))
                row.update(max_endpoint_diff_pp=delta,width_difference_pp=other["lp_width_pp"]-base["lp_width_pp"],
                           agreed_1e_5_pp=delta<=1e-5 and row.get("same_observations",False))
                disagreement+=not row["agreed_1e_5_pp"]
                if base.get("wall_s",0)>0:
                    row["baseline_over_pathrisk_total_s"]=other["wall_s"]/base["wall_s"]
                if base.get("lp_engine_only_s",0)>0:
                    row["baseline_over_pathrisk_lp_only_s"]=other["wall_s"]/base["lp_engine_only_s"]
            comparisons.append(row)
    for p in points:
        if p.get("stage9d_lo_pp") is None:
            m=index.get((p["network"],p["pair_id"],"OD_LINK","pathrisk"),{})
            if m.get("status")=="optimal":
                p["stage10_lo_pp"]=m["lp_lo_pp"];p["stage10_hi_pp"]=m["lp_hi_pp"]
        lo=p.get("stage9d_lo_pp",p.get("stage10_lo_pp"));hi=p.get("stage9d_hi_pp",p.get("stage10_hi_pp"))
        if lo is not None and hi is not None:
            p["interval_lo_pp"]=lo;p["interval_hi_pp"]=hi;p["interval_width_pp"]=hi-lo
            for m in ("meue","markov"):
                v=p[f"{m}_pp"]
                p[f"{m}_outside_interval_pp"]=max(0.,lo-v,v-hi)
                p[f"{m}_worst_case_abs_error_pp"]=max(abs(v-lo),abs(v-hi))
    base=Path(out)/"summary"
    csv_out(base/"interval_results.csv",interval)
    csv_out(base/"interval_comparisons.csv",comparisons)
    csv_out(base/"meue_fits.csv",fits)
    csv_out(base/"meue_points.csv",points)
    write(base/"summary.json",{"planned_tasks":len(tasks),"recorded_tasks":sum(statuses.values()),
          "method_status_counts":[{"method":m,"status":s,"count":n} for (m,s),n in sorted(statuses.items())],
          "paired_endpoint_disagreements":disagreement,"point_records":len(points)})
    return sum(statuses.values()),disagreement

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--data-root",default="/mnt/New_research1/Dataset/TransportationNetworks")
    ap.add_argument("--snapshot-root",default=str(ROOT/"outputs"/"stage9d_all"))
    ap.add_argument("--out",default=str(ROOT/"outputs"/"stage10_full"))
    ap.add_argument("--mode",choices=("smoke","full"),default="smoke")
    ap.add_argument("--methods",default="pathrisk,explicit,cg,meue")
    ap.add_argument("--workers",type=int,default=1)
    ap.add_argument("--resume",action="store_true")
    ap.add_argument("--worker",action="store_true")
    ap.add_argument("--job");ap.add_argument("--result")
    for k,v in DEFAULTS.items():
        ap.add_argument("--"+k.replace("_","-"),type=type(v),default=v)
    args=ap.parse_args()
    args.data_root=str(Path(args.data_root).resolve())
    args.snapshot_root=str(Path(args.snapshot_root).resolve())
    args.out=str(Path(args.out).resolve())
    if args.worker:
        worker(args);return
    limits={k:getattr(args,k) for k in DEFAULTS}
    if args.workers<1 or args.workers>4: ap.error("workers must be 1..4 (memory safety)")
    if any(v<=0 for v in limits.values()): ap.error("all limits must be positive")
    methods=args.methods.split(",")
    if not set(methods)<=set(METHODS+("meue",)): ap.error("invalid method list")
    targets=TARGETS["targets"]
    if args.mode=="smoke":
        # Two SiouxFalls controls, all 3 observation modes; one MEUE fit.
        targets=[r for r in targets if r["network"]=="SiouxFalls"] 
        targets=[next(r for r in targets if r["control"]==c) for c in ("open","closed")]
    nets=list(dict.fromkeys(r["network"] for r in targets))
    snapshot_check(args.snapshot_root,nets)
    tasks=[]
    for net in nets:
        for p in targets:
            if p["network"]!=net: continue
            for obs in MODES:
                for m in METHODS:
                    if m in methods: tasks.append(p|{"observation":obs,"method":m,"limits":limits})
        if "meue" in methods:
            pts=[p for p in TARGETS["point_targets"] if p["network"]==net]
            if args.mode=="smoke":
                allowed={r["pair_id"] for r in targets}
                pts=[p for p in pts if p["pair_id"] in allowed]
            tasks.append({"network":net,"method":"meue","point_targets":pts,"limits":limits})
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    import numpy, scipy
    manifest={"numpy":numpy.__version__,"scipy":scipy.__version__,"mode":args.mode,"targets":targets,"tasks":tasks,"limits":limits,"workers":args.workers,
              "python":sys.version,"platform":platform.platform(),"snapshot_root":str(args.snapshot_root),
              "data_root":str(args.data_root),"code_sha256":{p.name:hashfile(p) for p in HERE.glob("*.py")},
              "targets_sha256":hashfile(HERE/"targets.json")}
    mp=out/"manifest.json"
    if args.resume and mp.exists() and read(mp)!=manifest:
        raise RuntimeError("Resume refused: manifest differs; use fresh output directory.")
    write(mp,manifest)
    print(f"[PLAN] mode={args.mode} networks={len(nets)} pairs={len(targets)} "
          f"interval_cells={sum(t['method']!='meue' for t in tasks)} "
          f"MEUE_fits={sum(t['method']=='meue' for t in tasks)} total_jobs={len(tasks)} "
          f"point_predictions={sum(len(t.get('point_targets',[])) for t in tasks)} workers={args.workers} "
          f"hard_limit_s/job={limits['hard_seconds']}; no training epochs",flush=True)
    st=time.monotonic()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        fs=[pool.submit(run_job,t,args) for t in tasks]
        for j,f in enumerate(as_completed(fs),1):
            job,status=f.result()
            print(f"[{j}/{len(tasks)}] {job} {status} elapsed={time.monotonic()-st:.1f}s",flush=True)
    count,disagree=summarize(tasks,out)
    print(f"[DONE] recorded={count}/{len(tasks)} endpoint_disagreements={disagree} elapsed={time.monotonic()-st:.1f}s",flush=True)

if __name__=="__main__": main()


