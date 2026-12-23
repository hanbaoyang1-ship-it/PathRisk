"""Only Stage10.1 RMP clock correction. All LP model/pricing/basis logic is inherited."""
import math,time
import numpy as np
from baselines import Budget,check_time
from improved import PersistentMaster

def cumulative_limit(clock_before,remaining):
    """HiGHS time_limit is cumulative for a persistent Highs instance."""
    clock_before=float(clock_before);remaining=float(remaining)
    if not math.isfinite(clock_before) or clock_before<0 or not math.isfinite(remaining):
        raise ValueError("invalid HiGHS/wall clock")
    if remaining<=0:raise Budget("time_budget")
    return clock_before+remaining

class CorrectedMaster(PersistentMaster):
    def solve(self,deadline):
        check_time(deadline)
        # Previously: time_limit=remaining. This double-counted prior solver time.
        # The persistent solver has a cumulative clock, so grant its existing
        # elapsed algorithm time plus the actual remaining outer wall budget.
        if not callable(getattr(self.h,"getRunTime",None)):
            raise RuntimeError("highspy lacks getRunTime; cannot audit cumulative clock")
        clock_before=float(self.h.getRunTime())
        remaining_before=float(deadline-time.monotonic())
        solver_limit=cumulative_limit(clock_before,remaining_before)
        self.ok(self.h.setOptionValue("time_limit",solver_limit),"cumulative time limit")
        basis_before=bool(getattr(self.h.getBasis(),"valid",False))
        self.basis_valid_solves+=int(basis_before)
        t0=time.monotonic()
        rc=self.h.run();status=self.h.getModelStatus()
        rmp_s=time.monotonic()-t0
        clock_after=float(self.h.getRunTime())
        remaining_after=float(deadline-time.monotonic())
        info=self.h.getInfo()
        rec={"simplex_iterations":int(info.simplex_iteration_count),"rmp_s":rmp_s,
             "basis_valid_before":basis_before,"basis_valid_after":bool(getattr(self.h.getBasis(),"valid",False)),
             "solver_message":str(status),"highs_clock_before_s":clock_before,
             "highs_clock_after_s":clock_after,"highs_clock_delta_s":clock_after-clock_before,
             "wall_remaining_before_s":remaining_before,"wall_remaining_after_s":remaining_after,
             "highs_time_limit_s":solver_limit,
             "clock_budget_formula_error_s":abs(solver_limit-clock_before-remaining_before),
             "clock_nonmonotonic":bool(clock_after+1e-6<clock_before)}
        if rec["clock_nonmonotonic"]:
            # An unexpected solver-clock reset makes the timing interpretation unsafe.
            rec["status"]="solver_clock_reset";return rec,None,None
        if status!=self.hs.HighsModelStatus.kOptimal:
            if status==self.hs.HighsModelStatus.kTimeLimit:
                # Do not hide a still-premature stop. There is no silent retry
                # or relaxation of the configured wall limit.
                rec["early_time_limit"]=bool(remaining_after>2.0)
                rec["status"]="premature_solver_time_limit" if rec["early_time_limit"] else "time_limit"
            else:rec["status"]="rmp_failed"
            return rec,None,None
        self.ok(rc,"solve optimal")
        sol=self.h.getSolution()
        f=np.asarray(sol.col_value,dtype=float);y=np.asarray(sol.row_dual,dtype=float)
        if len(f)!=self.na+len(self.keys) or len(y)!=self.nr or not (np.isfinite(f).all() and np.isfinite(y).all()):
            raise RuntimeError("Invalid HiGHS primal/dual")
        art=f[:self.na];ff=f[self.na:]
        art_l1=float(np.sum(np.abs(art)))
        row=np.asarray(sol.row_value,dtype=float)
        eq=float(np.max(np.abs(row-self.obs.rhs),initial=0))
        real_eq=float(np.max(np.abs(row-art[:self.nr]+art[self.nr:]-self.obs.rhs),initial=0))
        neg=float(max(0,-np.min(f,initial=0)))
        objective=float(art.sum()) if self.phase=="phase1" else float(self.sign*(self.cols.c()@ff))
        rec.update(status="optimal",eq_res_scaled=eq,real_eq_res_scaled=real_eq,
                   neg_res_scaled=neg,artificial_l1_scaled=art_l1,objective_scaled=objective)
        return rec,ff,y
