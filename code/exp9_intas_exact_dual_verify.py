#!/usr/bin/env python3
"""
Exp 9 (R-final-1): Exact arbitrary-precision integer/Fraction dual upper-bound
verification for all 600 InTAS microscopic audit cells (300 AM + 300 PM).

Key guarantees (addressing PathRisk_Final_Revision_Checklist_29pages_CN.md §1):
1. Zero SUMO re-run: reads frozen clean_trips_full.json.gz (AM) and
   clean_trips_pm_full.json.gz (PM) + existing CSVs for cross-audit.
2. Pure equality-driven singleton elimination: fixed route variables are deduced
   strictly from len(row) == 1 and the observed aggregate integer RHS b (never
   using f_true to select or assign singletons); consistency with f_true is
   checked independently afterward.
3. Exact arbitrary-precision rational dual bounds: candidate HiGHS duals y are
   quantized to exact Python integers y_int = round(D * y) at scale D = 10^12;
   y_int^T b_red and every column residual r_j = D * c_j - (A_red^T y_int)_j are
   evaluated in exact arbitrary-precision Python int / fractions.Fraction with
   zero floating-point rounding assumptions.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_k] = "1"

import argparse
import csv
import gzip
import json
import math
import time
from collections import Counter, defaultdict, deque
from concurrent.futures import ProcessPoolExecutor, as_completed
from fractions import Fraction as F
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix, csr_matrix, vstack as svstack

DUAL_SCALE = 10**12
THRESH_FRAC = F(1, 100000)  # 1e-5 pp
G = {}


def exact_singleton_reduce_from_rhs(rows_cols: list[list[int]], rhs_in: list[int], n_cols: int):
    """
    Pure equality-driven iterative singleton elimination using ONLY (rows_cols, rhs_in).
    Never accesses ground-truth route vector f_true.
    """
    rhs = [int(v) for v in rhs_in]
    row_sets = [set(r) for r in rows_cols]
    col_rows = [[] for _ in range(n_cols)]
    for i, rs in enumerate(row_sets):
        for j in rs:
            col_rows[j].append(i)

    fixed: dict[int, int] = {}
    q = deque(i for i, rs in enumerate(row_sets) if len(rs) == 1)

    while q:
        i = q.popleft()
        rs = row_sets[i]
        if len(rs) != 1:
            continue
        j = next(iter(rs))
        val = int(rhs[i])
        if val < 0:
            raise RuntimeError(f"Infeasible negative singleton RHS {val} on col {j}")
        if j in fixed and fixed[j] != val:
            raise RuntimeError(f"Inconsistent singleton values on col {j}: {fixed[j]} vs {val}")
        fixed[j] = val
        for r_idx in col_rows[j]:
            if j in row_sets[r_idx]:
                row_sets[r_idx].remove(j)
                rhs[r_idx] -= val
                if len(row_sets[r_idx]) == 1:
                    q.append(r_idx)

    active_cols = [j for j in range(n_cols) if j not in fixed]
    col_map = {j: idx for idx, j in enumerate(active_cols)}
    seen_rows: dict[tuple[int, ...], int] = {}
    ar, ac, av = [], [], []
    b_int: list[int] = []
    col_inc: list[list[int]] = [[] for _ in range(len(active_cols))]

    for rs, r_val in zip(row_sets, rhs):
        if not rs:
            if r_val != 0:
                raise RuntimeError(f"Non-zero residual {r_val} on empty reduced row")
            continue
        key = tuple(sorted(col_map[j] for j in rs))
        if key in seen_rows:
            if b_int[seen_rows[key]] != int(r_val):
                raise RuntimeError("Duplicate row RHS mismatch")
            continue
        r_idx = len(b_int)
        seen_rows[key] = r_idx
        b_int.append(int(r_val))
        for c_new in key:
            ar.append(r_idx)
            ac.append(c_new)
            av.append(1.0)
            col_inc[c_new].append(r_idx)

    A_red = coo_matrix((av, (ar, ac)), shape=(len(b_int), len(active_cols)), dtype=float).tocsr()
    return fixed, active_cols, A_red, b_int, col_inc


def exact_rational_dual_bounds(
    A_red: csr_matrix,
    b_int: list[int],
    col_inc: list[list[int]],
    c_int: list[int],
    q_red_int: int,
    fixed_obj_int: int,
    Q_int: int,
):
    """
    Solve float LP only to obtain untrusted candidate dual multipliers y, then
    quantize y to exact integers at scale D = 10^12 and compute 100%-exact
    arbitrary-precision integer / Fraction outer bounds [R_lo, R_hi] and width U.
    """
    n = len(c_int)
    if n == 0:
        r_exact = F(100 * fixed_obj_int, Q_int)
        return r_exact, r_exact, F(0), 0, 0

    b_flt = np.array(b_int, dtype=float)
    c_flt = np.array(c_int, dtype=float)
    opts = {"primal_feasibility_tolerance": 1e-9, "dual_feasibility_tolerance": 1e-9}

    res_lo = linprog(c_flt, A_eq=A_red, b_eq=b_flt, bounds=(0, None), method="highs", options=opts)
    res_hi = linprog(-c_flt, A_eq=A_red, b_eq=b_flt, bounds=(0, None), method="highs", options=opts)
    assert res_lo.success and res_hi.success, f"LP failed: {res_lo.message} / {res_hi.message}"

    # 1. Exact lower bound on c^T f_red (scaled by D):
    # For any integer vector y_int, D * c^T f_red = y_int^T b_int + sum_j (D*c_j - (A^T y_int)_j) f_j
    # >= y_int^T b_int + q_red_int * min(0, min_j r_{-,j})
    best_lo_num = None
    best_viol_lo = 0
    for sgn in (1.0, -1.0):
        y_int = [int(round(DUAL_SCALE * sgn * float(v))) for v in res_lo.eqlin.marginals]
        yb = sum(yi * bi for yi, bi in zip(y_int, b_int))
        min_r = 0
        for j in range(n):
            rj = DUAL_SCALE * c_int[j] - sum(y_int[i] for i in col_inc[j])
            if rj < min_r:
                min_r = rj
        bound_num = yb + q_red_int * min_r
        if best_lo_num is None or bound_num > best_lo_num:
            best_lo_num = bound_num
            best_viol_lo = -min_r

    # 2. Exact upper bound on c^T f_red (scaled by D):
    # D * c^T f_red <= y_int^T b_int + q_red_int * max(0, max_j r_{+,j})
    best_hi_num = None
    best_viol_hi = 0
    for sgn in (1.0, -1.0):
        y_int = [int(round(DUAL_SCALE * sgn * float(v))) for v in res_hi.eqlin.marginals]
        yb = sum(yi * bi for yi, bi in zip(y_int, b_int))
        max_r = 0
        for j in range(n):
            rj = DUAL_SCALE * c_int[j] - sum(y_int[i] for i in col_inc[j])
            if rj > max_r:
                max_r = rj
        bound_num = yb + q_red_int * max_r
        if best_hi_num is None or bound_num < best_hi_num:
            best_hi_num = bound_num
            best_viol_hi = max_r

    r_lo = max(F(0), F(100 * (DUAL_SCALE * fixed_obj_int + best_lo_num), DUAL_SCALE * Q_int))
    r_hi = min(F(100), F(100 * (DUAL_SCALE * fixed_obj_int + best_hi_num), DUAL_SCALE * Q_int))
    u_exact = max(F(0), r_hi - r_lo)
    return r_lo, r_hi, u_exact, best_viol_lo, best_viol_hi


def build_legal_local_win32(a: int, b: int):
    routes = G["routes"]
    f_true = G["f_true"]
    win_cnt = Counter()
    win_routes = defaultdict(list)
    for j, r in enumerate(routes):
        if (a not in r) and (b not in r):
            continue
        cnt = int(f_true[j])
        L = len(r)
        for wlen in (3, 4, 5):
            if L < wlen:
                continue
            seen_in_r = set()
            for i in range(L - wlen + 1):
                w = r[i:i + wlen]
                if (a in w) == (b in w):
                    continue
                if w not in seen_in_r:
                    seen_in_r.add(w)
                    win_cnt[w] += cnt
                    win_routes[w].append(j)
    top32 = [w for w, _ in sorted(win_cnt.items(), key=lambda kv: (-kv[1], len(kv[0]), kv[0]))[:32]]
    return [(w, int(win_cnt[w]), win_routes[w]) for w in top32]


def verify_pair_exact(task):
    pid, stratum, a, b, hop, true_cc = task
    Q = G["Q"]
    period = G["period"]
    grid_m = G["grid_m"]
    routes = G["routes"]
    prev_lookup = G["prev_lookup"]

    true_frac = F(100 * int(true_cc), Q)
    c_full_int = [1 if (a in r and b in r) else 0 for r in routes]
    out = []

    def eval_tier(mname, fixed, acols, A_red, b_int, col_inc, n_win, inherited_from=None):
        ts = time.perf_counter()
        prev_row = prev_lookup.get((grid_m, pid, mname), {})
        l_prev_flt = float(prev_row.get("cert_lower_width_pp", "0.0"))
        u_prev_flt = float(prev_row.get("cert_upper_width_pp", "0.0"))
        prev_status = prev_row.get("status", "")

        if inherited_from is not None:
            r_lo, r_hi, u_ex = inherited_from
            v_lo = v_hi = 0
            exact_cls = "exact_zero_inherited" if u_ex == 0 else "eps_closed_inherited"
        else:
            fixed_obj = sum(val for j, val in fixed.items() if c_full_int[j] == 1)
            q_red = Q - sum(fixed.values())
            c_red_int = [c_full_int[j] for j in acols]
            r_lo, r_hi, u_ex, v_lo, v_hi = exact_rational_dual_bounds(
                A_red, b_int, col_inc, c_red_int, q_red, fixed_obj, Q
            )
            if u_ex == 0:
                exact_cls = "exact_zero"
            elif u_ex <= THRESH_FRAC:
                exact_cls = "eps_closed"
            else:
                exact_cls = "open_or_unresolved_upper"

        truth_enclosed = bool(r_lo <= true_frac <= r_hi)
        u_ex_flt = float(u_ex)
        l_le_u = bool(l_prev_flt <= u_ex_flt + 1e-12)
        if u_ex <= THRESH_FRAC:
            final_status = "certified_closed" if inherited_from is None else "certified_closed_inherited"
        elif prev_status == "certified_open" and l_prev_flt > 1e-5:
            final_status = "certified_open"
        else:
            final_status = "unresolved"

        return (r_lo, r_hi, u_ex), {
            "period": period,
            "grid_m": grid_m,
            "pair_id": pid,
            "stratum": stratum,
            "mode": mname,
            "hop": hop,
            "active_windows": n_win,
            "true_coexp_pp": round(float(true_frac), 8),
            "exact_r_lo_pp": round(float(r_lo), 10),
            "exact_r_hi_pp": round(float(r_hi), 10),
            "exact_upper_width_pp": float(f"{u_ex_flt:.10e}"),
            "exact_upper_num": str(u_ex.numerator),
            "exact_upper_den": str(u_ex.denominator),
            "prev_float_upper_pp": float(f"{u_prev_flt:.10e}"),
            "abs_diff_vs_float_pp": float(f"{abs(u_ex_flt - u_prev_flt):.3e}"),
            "prev_rational_lower_pp": round(l_prev_flt, 8),
            "max_int_dual_viol_scaled": max(v_lo, v_hi),
            "truth_enclosed_exact": truth_enclosed,
            "L_le_U_exact": l_le_u,
            "closure_kind": exact_cls,
            "final_status": final_status,
            "prev_status": prev_status,
            "status_unchanged": (final_status == prev_status),
            "wall_s": round(time.perf_counter() - ts, 4),
        }

    # 1. OD_LINK
    b_od, row_od = eval_tier("OD_LINK", G["od_fixed"], G["od_acols"], G["od_A"], G["od_bint"], G["od_cinc"], 0)
    out.append(row_od)
    inh = b_od if b_od[2] <= THRESH_FRAC else None

    # 2. ANON_TURN
    b_tr, row_tr = eval_tier("ANON_TURN", G["tr_fixed"], G["tr_acols"], G["tr_A"], G["tr_bint"], G["tr_cinc"], 0, inherited_from=inh)
    out.append(row_tr)
    if inh is None and b_tr[2] <= THRESH_FRAC:
        inh = b_tr

    # 3-5. TURN+WIN32 across k_min in (50, 10, 0)
    top32 = build_legal_local_win32(a, b)
    for kmin, mname in ((50, "WIN32_k50"), (10, "WIN32_k10"), (0, "WIN32_k0")):
        kept = [(w, cnt, rlist) for (w, cnt, rlist) in top32 if cnt >= kmin]
        n_win = len(kept)
        if inh is not None:
            b_w, row_w = eval_tier(mname, G["tr_fixed"], G["tr_acols"], G["tr_A"], G["tr_bint"], G["tr_cinc"], n_win, inherited_from=inh)
        else:
            tr_col_map = G["tr_col_map"]
            tr_fixed = G["tr_fixed"]
            extra_r, extra_c, extra_v = [], [], []
            extra_b_int = []
            cinc_w = [list(lst) for lst in G["tr_cinc"]]
            base_nrows = len(G["tr_bint"])
            row_i = 0
            for (_w, cnt, rlist) in kept:
                rem_rhs = int(cnt)
                act_js = []
                for j in rlist:
                    if j in tr_fixed:
                        rem_rhs -= tr_fixed[j]
                    else:
                        act_js.append(tr_col_map[j])
                if act_js:
                    for cj in act_js:
                        extra_r.append(row_i)
                        extra_c.append(cj)
                        extra_v.append(1.0)
                        cinc_w[cj].append(base_nrows + row_i)
                    extra_b_int.append(rem_rhs)
                    row_i += 1
                else:
                    assert rem_rhs == 0
            if extra_b_int:
                A_ext = coo_matrix((extra_v, (extra_r, extra_c)), shape=(row_i, len(G["tr_acols"])), dtype=float).tocsr()
                A_w = svstack([G["tr_A"], A_ext], format="csr")
                b_w_int = G["tr_bint"] + extra_b_int
            else:
                A_w, b_w_int = G["tr_A"], G["tr_bint"]
            b_w, row_w = eval_tier(mname, G["tr_fixed"], G["tr_acols"], A_w, b_w_int, cinc_w, n_win)
            if b_w[2] <= THRESH_FRAC:
                inh = b_w
        out.append(row_w)

    return out


def run_period(period: str, gz_path: Path, prev_csv: Path, grids: list[int], workers: int):
    with gzip.open(gz_path, "rt", encoding="utf-8") as f:
        D = json.load(f)
    macro_edges, trips, jxy = D["macro_edges"], D["trips"], D["junction_xy"]

    prev_lookup = {}
    if prev_csv.exists():
        with prev_csv.open("r", encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                prev_lookup[(int(r["grid_m"]), r["pair_id"], r["mode"])] = r

    out_t, in_t = defaultdict(set), defaultdict(set)
    starts, ends = set(), set()
    for seq in trips:
        starts.add(seq[0]); ends.add(seq[-1])
        for a, b in zip(seq, seq[1:]):
            out_t[a].add(b); in_t[b].add(a)
    nxt_map, prv_map = {}, {}
    for e1, outs in out_t.items():
        if len(outs) == 1:
            e2 = next(iter(outs))
            if e1 != e2 and len(in_t[e2]) == 1 and e1 not in ends and e2 not in starts:
                nxt_map[e1] = e2; prv_map[e2] = e1
    e2c, corridors = {}, []
    for e in sorted({e for s in trips for e in s}):
        if e in prv_map:
            continue
        ch, seen, cur = [e], {e}, e
        while cur in nxt_map and nxt_map[cur] not in seen:
            nx = nxt_map[cur]
            if macro_edges[ch[0]]["u"] == macro_edges[nx]["v"]:
                break
            ch.append(nx); seen.add(nx); cur = nx
        cid = len(corridors)
        corridors.append({"id": cid, "u": macro_edges[ch[0]]["u"], "v": macro_edges[ch[-1]]["v"], "members": ch})
        for x in ch:
            e2c[x] = cid

    ctrips = []
    for seq in trips:
        cseq, i = [], 0
        while i < len(seq):
            cid = e2c[seq[i]]; cseq.append(cid); i += len(corridors[cid]["members"])
        ctrips.append(cseq)

    Q = len(ctrips)
    uniq = sorted(Counter(tuple(s) for s in ctrips).items())
    routes = [r for r, _ in uniq]
    f_true = np.array([c for _, c in uniq], dtype=np.int64)
    R = len(routes)
    link_cnt = Counter(e for s in ctrips for e in s)

    adj = defaultdict(list)
    for c in corridors:
        adj[c["u"]].append((c["v"], c["id"]))

    def edge_hop(a, b):
        best = 999
        for s_e, d_e in ((a, b), (b, a)):
            st, tg = corridors[s_e]["v"], corridors[d_e]["u"]
            if st == tg:
                return 1
            q, seen = deque([(st, 1)]), {st}
            while q:
                u, d = q.popleft()
                if d >= best or d >= 18:
                    continue
                for v, _ in adj[u]:
                    if v == tg:
                        best = min(best, d + 1); break
                    if v not in seen:
                        seen.add(v); q.append((v, d + 1))
        return best

    hi_set = {e for e, c in link_cnt.items() if c >= 200}
    co_cnt = Counter()
    for r, cnt in uniq:
        pres = [e for e in r if e in hi_set]
        for i in range(len(pres)):
            for j in range(i + 1, len(pres)):
                a, b = (pres[i], pres[j]) if pres[i] < pres[j] else (pres[j], pres[i])
                co_cnt[(a, b)] += cnt

    picked = {"Near_2_3": [], "Mid_4_6": [], "Far_ge7": []}
    used = set()
    for (a, b), cc in sorted(co_cnt.items(), key=lambda kv: (-kv[1], kv[0])):
        if all(len(v) >= 10 for v in picked.values()):
            break
        if a in used or b in used:
            continue
        if cc < 30 or cc > 0.90 * min(link_cnt[a], link_cnt[b]):
            continue
        h = edge_hop(a, b)
        if h < 2:
            continue
        st = "Near_2_3" if h <= 3 else ("Mid_4_6" if h <= 6 else "Far_ge7")
        if len(picked[st]) < 10:
            picked[st].append((a, b, h, cc))
            used.add(a); used.add(b)

    prefix = "intas" if period == "AM" else "intas_pm"
    tasks = []
    idx = 0
    for st in ("Near_2_3", "Mid_4_6", "Far_ge7"):
        for (a, b, h, cc) in picked[st]:
            tasks.append((f"{prefix}_{idx:02d}", st, a, b, h, cc))
            idx += 1

    lk_groups = defaultdict(list)
    tr_groups = defaultdict(list)
    for j, r in enumerate(routes):
        for e in r:
            lk_groups[e].append(j)
        for t in zip(r, r[1:]):
            tr_groups[t].append(j)

    period_rows = []
    for grid_m in grids:
        def cell(jid):
            x, y = jxy[jid]
            return (int(math.floor(x / grid_m)), int(math.floor(y / grid_m)))

        od_groups = defaultdict(list)
        for j, r in enumerate(routes):
            od_groups[(cell(corridors[r[0]]["u"]), cell(corridors[r[-1]]["v"]))].append(j)

        od_rows = list(od_groups.values()) + list(lk_groups.values())
        od_rhs = [sum(int(f_true[j]) for j in rw) for rw in od_rows]
        tr_rows = od_rows + list(tr_groups.values())
        tr_rhs = [sum(int(f_true[j]) for j in rw) for rw in tr_rows]

        # Pure RHS-driven singleton reduction + independent f_true consistency check
        od_fixed, od_acols, od_A, od_bint, od_cinc = exact_singleton_reduce_from_rhs(od_rows, od_rhs, R)
        tr_fixed, tr_acols, tr_A, tr_bint, tr_cinc = exact_singleton_reduce_from_rhs(tr_rows, tr_rhs, R)
        assert all(val == int(f_true[j]) for j, val in od_fixed.items())
        assert all(val == int(f_true[j]) for j, val in tr_fixed.items())

        G.clear()
        G.update({
            "period": period, "grid_m": grid_m, "Q": Q, "routes": routes, "f_true": f_true,
            "prev_lookup": prev_lookup,
            "od_fixed": od_fixed, "od_acols": od_acols, "od_A": od_A, "od_bint": od_bint, "od_cinc": od_cinc,
            "tr_fixed": tr_fixed, "tr_acols": tr_acols, "tr_A": tr_A, "tr_bint": tr_bint, "tr_cinc": tr_cinc,
            "tr_col_map": {j: i for i, j in enumerate(tr_acols)},
        })

        print(f"[EXP9 {period} {grid_m}m] Exact integer dual verification across {len(tasks)} pairs...", flush=True)
        grid_out = []
        with ProcessPoolExecutor(max_workers=min(workers, len(tasks))) as ex:
            futs = [ex.submit(verify_pair_exact, tk) for tk in tasks]
            for fut in as_completed(futs):
                grid_out.extend(fut.result())

        mode_order = ["OD_LINK", "ANON_TURN", "WIN32_k50", "WIN32_k10", "WIN32_k0"]
        grid_out.sort(key=lambda r: (r["pair_id"], mode_order.index(r["mode"])))
        period_rows.extend(grid_out)

    return period_rows


def main() -> None:
    p = argparse.ArgumentParser(description="Exp 9: Exact integer/Fraction dual upper-bound audit for 600 InTAS cells.")
    p.add_argument("--am-gz", type=Path, default=Path("outputs/exp7_intas/clean_trips_full.json.gz"))
    p.add_argument("--am-csv", type=Path, default=Path("outputs/exp7_intas/exp7b_v2_intas_audit_full.csv"))
    p.add_argument("--pm-gz", type=Path, default=Path("outputs/exp8_intas_pm/clean_trips_pm_full.json.gz"))
    p.add_argument("--pm-csv", type=Path, default=Path("outputs/exp8_intas_pm/exp8b_pm_intas_audit_full.csv"))
    p.add_argument("--out", type=Path, default=Path("outputs/exp9_intas_exact_dual"))
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()

    t0 = time.perf_counter()
    args.out.mkdir(parents=True, exist_ok=True)
    all_rows = []
    all_rows.extend(run_period("AM", args.am_gz, args.am_csv, [1500, 1000], args.workers))
    all_rows.extend(run_period("PM", args.pm_gz, args.pm_csv, [1500, 1000], args.workers))

    out_csv = args.out / "exp9_intas_exact_dual_600.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)

    closed_rows = [r for r in all_rows if r["final_status"].startswith("certified_closed")]
    open_rows = [r for r in all_rows if r["final_status"] == "certified_open"]
    unres_rows = [r for r in all_rows if r["final_status"] == "unresolved"]

    summary = {
        "task": "R-final-1_exact_rational_dual_upper_verification_600_cells",
        "dual_integer_scale_D": DUAL_SCALE,
        "total_cells": len(all_rows),
        "all_truth_enclosed_exact": all(r["truth_enclosed_exact"] for r in all_rows),
        "all_L_le_U_exact": all(r["L_le_U_exact"] for r in all_rows),
        "all_statuses_unchanged_vs_v2": all(r["status_unchanged"] for r in all_rows),
        "counts": {
            "certified_closed": len(closed_rows),
            "exact_zero_total": sum(1 for r in closed_rows if r["closure_kind"].startswith("exact_zero")),
            "eps_closed_total": sum(1 for r in closed_rows if r["closure_kind"].startswith("eps_closed")),
            "certified_open": len(open_rows),
            "unresolved": len(unres_rows),
        },
        "max_closed_exact_upper_pp": max((r["exact_upper_width_pp"] for r in closed_rows), default=0.0),
        "max_abs_diff_exact_vs_float_pp": max((r["abs_diff_vs_float_pp"] for r in all_rows), default=0.0),
        "wall_s": round(time.perf_counter() - t0, 2),
    }
    out_json = args.out / "exp9_intas_exact_dual_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    print(f"[DONE] Saved {out_json} and {out_csv}", flush=True)


if __name__ == "__main__":
    main()
