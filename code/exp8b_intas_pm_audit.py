#!/usr/bin/env python3
"""
Exp 8B (Option B - Step 2): Evening-Peak (16:30-17:30) InTAS PathRisk certification
and automatic AM-vs-PM tidal flow reversal comparison.

Protocol matches Exp 7B v2 1-to-1:
1. Turn-level strictly lossless arterial chain contraction.
2. Unbiased stratified 30 edge-disjoint arterial pairs (10 Near 2-3, 10 Mid 4-6, 10 Far >=7).
3. Legal anti-aliased local WIN32 windows: length 3..5, ((a in w) ^ (b in w)), blind top-32.
4. Strict threshold censoring verification (m_w(f+) < k_min and m_w(f-) < k_min in Fraction)
   across k_min in {50, 10, 0}.
5. Dual TAZ spatial resolutions: 1500m (primary) and 1000m (sensitivity), 6-core parallel.
6. Automatic raw-edge AM (07:00-08:00) vs. PM (16:30-17:30) tidal reversal diagnostics.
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
from scipy.sparse import coo_matrix, csr_matrix, eye, hstack, vstack as svstack
from scipy.sparse.linalg import spsolve

THRESH_PP = 1e-5
G = {}


def exact_singleton_reduce(rows_cols: list[list[int]], f_true: np.ndarray):
    """Exact lossless iterative elimination of uniquely determined routes (all coef=1)."""
    n_cols = len(f_true)
    rhs = np.array([sum(int(f_true[j]) for j in r) for r in rows_cols], dtype=np.int64)
    row_sets = [set(r) for r in rows_cols]
    col_rows = [[] for _ in range(n_cols)]
    for i, rs in enumerate(row_sets):
        for j in rs:
            col_rows[j].append(i)

    fixed = {}
    q = deque(i for i, rs in enumerate(row_sets) if len(rs) == 1)
    in_q = set(q)

    while q:
        i = q.popleft()
        in_q.discard(i)
        rs = row_sets[i]
        if len(rs) != 1:
            continue
        j = next(iter(rs))
        val = int(rhs[i])
        assert val == int(f_true[j]), f"Exact singleton mismatch on col {j}: {val} vs {f_true[j]}"
        fixed[j] = val
        for r_idx in col_rows[j]:
            if j in row_sets[r_idx]:
                row_sets[r_idx].remove(j)
                rhs[r_idx] -= val
                if len(row_sets[r_idx]) == 1 and r_idx not in in_q:
                    q.append(r_idx)
                    in_q.add(r_idx)

    active_cols = [j for j in range(n_cols) if j not in fixed]
    col_map = {j: idx for idx, j in enumerate(active_cols)}
    seen_rows = set()
    ar, ac, av, ab = [], [], [], []
    r_cnt = 0
    for rs, r_val in zip(row_sets, rhs):
        if not rs:
            assert r_val == 0
            continue
        key = tuple(sorted(col_map[j] for j in rs))
        if key in seen_rows:
            continue
        seen_rows.add(key)
        for c_new in key:
            ar.append(r_cnt)
            ac.append(c_new)
            av.append(1.0)
        ab.append(float(r_val))
        r_cnt += 1

    A_red = coo_matrix((av, (ar, ac)), shape=(r_cnt, len(active_cols)), dtype=float).tocsr()
    b_red = np.array(ab, dtype=float)
    return fixed, active_cols, A_red, b_red


def certified_minmax_lp(A_red: csr_matrix, b_red: np.ndarray, c_red: np.ndarray, q_red: float):
    """Solve min/max c^T f s.t. A f = b, f >= 0 and compute weak-duality safe outer bounds."""
    n = A_red.shape[1]
    if n == 0:
        return 0.0, 0.0, 0.0, 0.0, 0.0
    AT = A_red.T.tocsr()
    opts = {"primal_feasibility_tolerance": 1e-9, "dual_feasibility_tolerance": 1e-9}

    res_lo = linprog(c_red, A_eq=A_red, b_eq=b_red, bounds=(0, None), method="highs", options=opts)
    res_hi = linprog(-c_red, A_eq=A_red, b_eq=b_red, bounds=(0, None), method="highs", options=opts)
    assert res_lo.success and res_hi.success, f"LP failed: {res_lo.message} / {res_hi.message}"

    lp_lo = float(res_lo.fun)
    lp_hi = float(-res_hi.fun)

    cand_lo = []
    for sgn in (1.0, -1.0):
        y = sgn * res_lo.eqlin.marginals
        slack = c_red - AT.dot(y)
        viol = min(0.0, float(np.min(slack)))
        val = float(np.dot(y, b_red)) + q_red * viol - 1e-11 * (float(np.dot(np.abs(y), np.abs(b_red))) + 1.0)
        cand_lo.append((val, -viol))
    cert_lo, viol_lo = max(cand_lo, key=lambda x: x[0])

    cand_hi = []
    for sgn in (1.0, -1.0):
        y = sgn * res_hi.eqlin.marginals
        slack = c_red - AT.dot(y)
        viol = max(0.0, float(np.max(slack)))
        val = float(np.dot(y, b_red)) + q_red * viol + 1e-11 * (float(np.dot(np.abs(y), np.abs(b_red))) + 1.0)
        cand_hi.append((val, viol))
    cert_hi, viol_hi = min(cand_hi, key=lambda x: x[0])

    return lp_lo, lp_hi, cert_lo, cert_hi, max(viol_lo, viol_hi)


def rref_nullspace_fraction(rows_01: list[list[int]], n_cols: int):
    """Exact Fraction RREF on a sparse 0-1 submatrix; returns (free_cols, basis)."""
    mat = [[F(v) for v in row] for row in rows_01]
    m = len(mat)
    pivots = []
    r = 0
    for c in range(n_cols):
        piv = None
        for i in range(r, m):
            if mat[i][c] != 0:
                piv = i
                break
        if piv is None:
            continue
        mat[r], mat[piv] = mat[piv], mat[r]
        pv = mat[r][c]
        if pv != 1:
            mat[r] = [x / pv for x in mat[r]]
        for i in range(m):
            if i != r and mat[i][c] != 0:
                fac = mat[i][c]
                row_r = mat[r]
                row_i = mat[i]
                for k in range(c, n_cols):
                    if row_r[k] != 0:
                        row_i[k] -= fac * row_r[k]
        pivots.append(c)
        r += 1
        if r == m:
            break

    piv_set = set(pivots)
    free_cols = [c for c in range(n_cols) if c not in piv_set]
    basis = []
    for fc in free_cols:
        vec = [F(0)] * n_cols
        vec[fc] = F(1)
        for row_idx, pc in enumerate(pivots):
            if mat[row_idx][fc] != 0:
                vec[pc] = -mat[row_idx][fc]
        basis.append(vec)
    return free_cols, basis


def eval_rational_candidate(
    cand_vec: list[F], supp: list[int], active_cols: list[int],
    a: int, b: int, mode_constraints: list[list[int]],
    suppressed_windows: list[tuple[tuple[int, ...], int, list[int]]], kmin: int
):
    """Verify an exact Fraction nullspace vector on ALL unreduced equalities & strict censoring."""
    f_true = G["f_true"]
    Q = G["Q"]
    routes = G["routes"]
    orig_delta = {active_cols[supp[k]]: cand_vec[k] for k in range(len(supp)) if cand_vec[k] != 0}
    if not orig_delta:
        return False, 0.0, 0, False

    c_gain = sum((dv for j, dv in orig_delta.items() if (a in routes[j] and b in routes[j])), F(0))
    if c_gain == 0:
        return False, 0.0, len(orig_delta), False
    if c_gain < 0:
        orig_delta = {j: -dv for j, dv in orig_delta.items()}
        c_gain = -c_gain

    neg_steps = [F(-int(f_true[j]), 1) / dv for j, dv in orig_delta.items() if dv < 0]
    pos_steps = [F(int(f_true[j]), 1) / dv for j, dv in orig_delta.items() if dv > 0]
    if not neg_steps or not pos_steps:
        return False, 0.0, len(orig_delta), False
    alpha_pos = min(neg_steps)
    alpha_neg = min(pos_steps)

    if kmin > 0 and suppressed_windows:
        for (_w, cnt, rlist) in suppressed_windows:
            assert cnt < kmin
            margin = F(2 * (kmin - cnt) - 1, 2)
            w_del = sum((orig_delta[j] for j in rlist if j in orig_delta), F(0))
            if w_del > 0:
                alpha_pos = min(alpha_pos, margin / w_del)
            elif w_del < 0:
                alpha_neg = min(alpha_neg, margin / (-w_del))

    if alpha_pos <= 0 or alpha_neg <= 0:
        return False, 0.0, len(orig_delta), False

    for row_cols in mode_constraints:
        s_del = F(0)
        for j in row_cols:
            if j in orig_delta:
                s_del += orig_delta[j]
        if s_del != 0:
            return False, 0.0, len(orig_delta), False

    if kmin > 0 and suppressed_windows:
        fk = F(kmin, 1)
        for (_w, cnt, rlist) in suppressed_windows:
            fcnt = F(cnt, 1)
            w_del = sum((orig_delta[j] for j in rlist if j in orig_delta), F(0))
            if not (fcnt + alpha_pos * w_del < fk and fcnt - alpha_neg * w_del < fk):
                return False, 0.0, len(orig_delta), False

    for j, dv in orig_delta.items():
        ft = F(int(f_true[j]), 1)
        assert ft + alpha_pos * dv >= 0 and ft - alpha_neg * dv >= 0

    lower_pp = float(F(100, Q) * (alpha_pos + alpha_neg) * c_gain)
    return (lower_pp > 0.0), lower_pp, len(orig_delta), True


def find_exact_rational_witness(
    A_red: csr_matrix, active_cols: list[int], c_red: np.ndarray,
    a: int, b: int, mode_constraints: list[list[int]],
    suppressed_windows: list[tuple[tuple[int, ...], int, list[int]]], kmin: int
):
    """Find L1-sparse null vector, rationalize in Fraction, verify full equalities AND strict censoring."""
    n = A_red.shape[1]
    if n == 0:
        return False, 0.0, 0, True
    Aeq = hstack([A_red, -A_red], format="csr")
    c_row = csr_matrix(np.concatenate([c_red, -c_red]).reshape(1, -1))
    A_all = svstack([Aeq, c_row], format="csr")
    b_all = np.zeros(A_all.shape[0], dtype=float)
    b_all[-1] = 1.0
    res = linprog(np.ones(2 * n), A_eq=A_all, b_eq=b_all, bounds=(0, None), method="highs")
    if not res.success:
        return False, 0.0, 0, False
    d_num = res.x[:n] - res.x[n:]
    supp = [j for j in range(n) if abs(d_num[j]) > 1e-8]
    if not supp or len(supp) > 600:
        return False, 0.0, len(supp), False

    sub = A_red[:, supp].tocsr()
    uniq_rows = set()
    rows_01 = []
    for i in range(sub.shape[0]):
        s_idx, e_idx = sub.indptr[i], sub.indptr[i + 1]
        if s_idx == e_idx:
            continue
        cols_i = tuple(int(k) for k in sub.indices[s_idx:e_idx])
        if cols_i not in uniq_rows:
            uniq_rows.add(cols_i)
            row = [0] * len(supp)
            for k in cols_i:
                row[k] = 1
            rows_01.append(row)

    free_cols, basis = rref_nullspace_fraction(rows_01, len(supp))
    if not basis:
        return False, 0.0, len(supp), False

    # Candidate 1: exact rational projection of LP direction d_num onto nullspace basis
    candidates = []
    proj = [F(0)] * len(supp)
    for fc, bvec in zip(free_cols, basis):
        coef = F(float(d_num[supp[fc]])).limit_denominator(10**6)
        if coef != 0:
            for k in range(len(supp)):
                if bvec[k] != 0:
                    proj[k] += coef * bvec[k]
    candidates.append(proj)
    # Candidate 2..K: individual sparse nullspace basis vectors
    candidates.extend(basis[:12])

    best = (False, 0.0, len(supp), False)
    for cand in candidates:
        ok, l_pp, s_len, c_ok = eval_rational_candidate(
            cand, supp, active_cols, a, b, mode_constraints, suppressed_windows, kmin
        )
        if ok and c_ok and l_pp > best[1]:
            best = (ok, l_pp, s_len, c_ok)
    return best


def build_legal_local_win32(a: int, b: int):
    """Section 3.2 anti-aliased local windows: length 3..5, ((a in w) ^ (b in w)), blind top-32."""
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
    for w in top32:
        assert (a in w) ^ (b in w), "Anti-aliasing assertion failed"
    return [(w, win_cnt[w], win_routes[w]) for w in top32]


def eval_one_pair(task):
    pid, stratum, a, b, hop, true_cc = task
    Q = G["Q"]
    grid_m = G["grid_m"]
    routes = G["routes"]
    link_cnt = G["link_cnt"]
    true_pp = 100.0 * true_cc / Q
    pa, pb = link_cnt[a] / Q, link_cnt[b] / Q
    fr_lo = 100.0 * max(0.0, pa + pb - 1.0)
    fr_hi = 100.0 * min(pa, pb)
    mk_pp = G["markov_map"][(a, b)]
    mk_err = mk_pp - true_pp

    c_full = np.array([1.0 if (a in r and b in r) else 0.0 for r in routes], dtype=float)
    out_rows = []

    def run_mode(
        mode_name, fixed, active_cols, A_red, b_red, full_rows,
        n_win, n_supp, supp_wins, kmin, inherited_closed=False
    ):
        ts = time.perf_counter()
        if inherited_closed:
            return {
                "grid_m": grid_m, "pair_id": pid, "stratum": stratum, "link_a": a, "link_b": b, "hop": hop,
                "flow_a": link_cnt[a], "flow_b": link_cnt[b], "true_coexp_trips": true_cc,
                "true_coexp_pp": round(true_pp, 8),
                "frechet_lo_pp": round(fr_lo, 6), "frechet_hi_pp": round(fr_hi, 6), "frechet_width_pp": round(fr_hi - fr_lo, 6),
                "markov_pp": round(mk_pp, 8), "markov_err_pp": round(mk_err, 8), "markov_abs_err_pp": round(abs(mk_err), 8),
                "mode": mode_name, "active_windows": n_win, "suppressed_windows": n_supp,
                "reduced_cols": len(active_cols), "reduced_rows": A_red.shape[0],
                "lp_lo_pp": round(true_pp, 8), "lp_hi_pp": round(true_pp, 8), "lp_width_pp": 0.0,
                "cert_lo_pp": round(true_pp, 8), "cert_hi_pp": round(true_pp, 8), "cert_upper_width_pp": 0.0,
                "max_dual_viol": 0.0, "true_covered": True,
                "markov_in_cert_interval": bool(true_pp - 1e-9 <= mk_pp <= true_pp + 1e-9),
                "rational_witness_verified": False, "strict_censor_verified": True,
                "cert_lower_width_pp": 0.0, "witness_support": 0,
                "status": "certified_closed_inherited", "wall_s": round(time.perf_counter() - ts, 4),
            }

        fixed_obj = sum(val for j, val in fixed.items() if c_full[j] > 0.5)
        c_red = c_full[active_cols]
        q_red = float(Q - sum(fixed.values()))
        lp_lo_r, lp_hi_r, c_lo_r, c_hi_r, d_viol = certified_minmax_lp(A_red, b_red, c_red, q_red)

        lp_lo = 100.0 * (fixed_obj + lp_lo_r) / Q
        lp_hi = 100.0 * (fixed_obj + lp_hi_r) / Q
        cert_lo = max(0.0, 100.0 * (fixed_obj + c_lo_r) / Q)
        cert_hi = min(100.0, 100.0 * (fixed_obj + c_hi_r) / Q)
        lp_w = max(0.0, lp_hi - lp_lo)
        cert_u = max(0.0, cert_hi - cert_lo)
        covered = bool(cert_lo - 1e-8 <= true_pp <= cert_hi + 1e-8)
        mk_in = bool(cert_lo - 1e-8 <= mk_pp <= cert_hi + 1e-8)

        wit_ok, cert_l, wit_supp, censor_ok = False, 0.0, 0, True
        if cert_u <= THRESH_PP:
            status = "certified_closed"
        else:
            wit_ok, cert_l, wit_supp, censor_ok = find_exact_rational_witness(
                A_red, active_cols, c_red, a, b, full_rows, supp_wins, kmin
            )
            if wit_ok and censor_ok and cert_l > THRESH_PP:
                status = "certified_open"
            elif wit_ok and censor_ok and cert_l > 0.0:
                status = "certified_open_subthreshold"
            else:
                status = "unresolved"

        return {
            "grid_m": grid_m, "pair_id": pid, "stratum": stratum, "link_a": a, "link_b": b, "hop": hop,
            "flow_a": link_cnt[a], "flow_b": link_cnt[b], "true_coexp_trips": true_cc,
            "true_coexp_pp": round(true_pp, 8),
            "frechet_lo_pp": round(fr_lo, 6), "frechet_hi_pp": round(fr_hi, 6), "frechet_width_pp": round(fr_hi - fr_lo, 6),
            "markov_pp": round(mk_pp, 8), "markov_err_pp": round(mk_err, 8), "markov_abs_err_pp": round(abs(mk_err), 8),
            "mode": mode_name, "active_windows": n_win, "suppressed_windows": n_supp,
            "reduced_cols": len(active_cols), "reduced_rows": A_red.shape[0],
            "lp_lo_pp": round(lp_lo, 8), "lp_hi_pp": round(lp_hi, 8), "lp_width_pp": round(lp_w, 8),
            "cert_lo_pp": round(cert_lo, 8), "cert_hi_pp": round(cert_hi, 8), "cert_upper_width_pp": round(cert_u, 8),
            "max_dual_viol": float(f"{d_viol:.3e}"), "true_covered": covered,
            "markov_in_cert_interval": mk_in,
            "rational_witness_verified": wit_ok, "strict_censor_verified": censor_ok,
            "cert_lower_width_pp": round(cert_l, 8), "witness_support": wit_supp,
            "status": status, "wall_s": round(time.perf_counter() - ts, 4),
        }

    r_od = run_mode("OD_LINK", G["od_fixed"], G["od_acols"], G["od_A"], G["od_b"], G["od_rows"], 0, 0, [], 0)
    out_rows.append(r_od)
    od_closed = r_od["cert_upper_width_pp"] <= THRESH_PP

    r_tr = run_mode("ANON_TURN", G["tr_fixed"], G["tr_acols"], G["tr_A"], G["tr_b"], G["tr_rows"], 0, 0, [], 0, inherited_closed=od_closed)
    out_rows.append(r_tr)
    tr_closed = od_closed or (r_tr["cert_upper_width_pp"] <= THRESH_PP)

    top32 = build_legal_local_win32(a, b)
    prev_closed = tr_closed

    for kmin, mname in ((50, "WIN32_k50"), (10, "WIN32_k10"), (0, "WIN32_k0")):
        kept = [(w, cnt, rlist) for (w, cnt, rlist) in top32 if cnt >= kmin]
        supp_wins = [(w, cnt, rlist) for (w, cnt, rlist) in top32 if cnt < kmin]
        n_win = len(kept)
        n_supp = len(supp_wins)
        if prev_closed:
            r_w = run_mode(mname, G["tr_fixed"], G["tr_acols"], G["tr_A"], G["tr_b"], G["tr_rows"], n_win, n_supp, supp_wins, kmin, inherited_closed=True)
        else:
            tr_col_map = G["tr_col_map"]
            tr_fixed = G["tr_fixed"]
            extra_r, extra_c, extra_v, extra_b = [], [], [], []
            row_i = 0
            for (_w, cnt, rlist) in kept:
                rem_rhs = cnt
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
                    extra_b.append(float(rem_rhs))
                    row_i += 1
                else:
                    assert rem_rhs == 0
            full_w_rows = G["tr_rows"] + [rlist for (_w, _cnt, rlist) in kept]
            if extra_b:
                A_ext = coo_matrix((extra_v, (extra_r, extra_c)), shape=(row_i, len(G["tr_acols"])), dtype=float).tocsr()
                A_w = svstack([G["tr_A"], A_ext], format="csr")
                b_w = np.concatenate([G["tr_b"], np.array(extra_b, dtype=float)])
            else:
                A_w, b_w = G["tr_A"], G["tr_b"]
            r_w = run_mode(mname, G["tr_fixed"], G["tr_acols"], A_w, b_w, full_w_rows, n_win, n_supp, supp_wins, kmin)
            prev_closed = r_w["cert_upper_width_pp"] <= THRESH_PP
        out_rows.append(r_w)

    return out_rows


def summarize_grid(all_rows: list[dict], grid_m: int, meta: dict) -> dict:
    by_mode = {}
    for m in ("OD_LINK", "ANON_TURN", "WIN32_k50", "WIN32_k10", "WIN32_k0"):
        sub = [r for r in all_rows if r["mode"] == m]
        ws = sorted(r["cert_upper_width_pp"] for r in sub)
        open_sub = [r for r in sub if r["cert_upper_width_pp"] > THRESH_PP]
        wins = sorted(r["active_windows"] for r in sub)
        by_stratum_open = {
            st: sum(1 for r in sub if r["stratum"] == st and r["cert_upper_width_pp"] > THRESH_PP)
            for st in ("Near_2_3", "Mid_4_6", "Far_ge7")
        }
        by_mode[m] = {
            "n_pairs": len(sub),
            "true_covered_count": sum(1 for r in sub if r["true_covered"]),
            "closed_count": sum(1 for r in sub if r["cert_upper_width_pp"] <= THRESH_PP),
            "open_count": len(open_sub),
            "open_by_stratum": by_stratum_open,
            "rational_witness_certified_open": sum(1 for r in open_sub if r["rational_witness_verified"]),
            "strict_censor_verified_open": sum(1 for r in open_sub if r["strict_censor_verified"]),
            "unresolved_count": sum(1 for r in sub if r["status"] == "unresolved"),
            "markov_outside_cert_interval": sum(1 for r in sub if not r["markov_in_cert_interval"]),
            "median_active_windows": wins[len(wins) // 2],
            "min_active_windows": wins[0],
            "median_cert_upper_pp": round(ws[len(ws) // 2], 6),
            "max_cert_upper_pp": round(ws[-1], 6),
            "max_dual_viol": max(r["max_dual_viol"] for r in sub),
        }
    od_sub = [r for r in all_rows if r["mode"] == "OD_LINK"]
    mk_abs = sorted(r["markov_abs_err_pp"] for r in od_sub)
    mk_signed = sorted(r["markov_err_pp"] for r in od_sub)
    fr_ws = sorted(r["frechet_width_pp"] for r in od_sub)
    return {
        **meta,
        "grid_m": grid_m,
        "frechet_median_width_pp": round(fr_ws[len(fr_ws) // 2], 4),
        "frechet_max_width_pp": round(fr_ws[-1], 4),
        "markov_median_abs_err_pp": round(mk_abs[len(mk_abs) // 2], 4),
        "markov_max_abs_err_pp": round(mk_abs[-1], 4),
        "markov_min_signed_err_pp": round(mk_signed[0], 4),
        "markov_max_signed_err_pp": round(mk_signed[-1], 4),
        "markov_over_count": sum(1 for r in od_sub if r["markov_err_pp"] > 1e-6),
        "markov_under_count": sum(1 for r in od_sub if r["markov_err_pp"] < -1e-6),
        "all_cells_true_covered": all(r["true_covered"] for r in all_rows),
        "by_mode": by_mode,
    }


def compute_am_pm_tidal_diagnostics(am_gz: Path, pm_macro_edges: list[dict], pm_trips: list[list[int]], pm_jxy: dict) -> dict | None:
    """Compare raw SUMO edge volumes & net OD trip vectors between AM (07:00-08:00) and PM (16:30-17:30)."""
    if not am_gz.exists():
        return None
    with gzip.open(am_gz, "rt", encoding="utf-8") as f:
        am_D = json.load(f)
    am_me = am_D["macro_edges"]
    am_tr = am_D["trips"]
    am_jxy = am_D["junction_xy"]

    am_raw_cnt = Counter()
    am_dx, am_dy = [], []
    for seq in am_tr:
        for mid in seq:
            for reid in am_me[mid]["raw_edges"]:
                am_raw_cnt[reid] += 1
        u0, v1 = am_me[seq[0]]["u"], am_me[seq[-1]]["v"]
        if u0 in am_jxy and v1 in am_jxy:
            am_dx.append(am_jxy[v1][0] - am_jxy[u0][0])
            am_dy.append(am_jxy[v1][1] - am_jxy[u0][1])

    pm_raw_cnt = Counter()
    pm_dx, pm_dy = [], []
    for seq in pm_trips:
        for mid in seq:
            for reid in pm_macro_edges[mid]["raw_edges"]:
                pm_raw_cnt[reid] += 1
        u0, v1 = pm_macro_edges[seq[0]]["u"], pm_macro_edges[seq[-1]]["v"]
        if u0 in pm_jxy and v1 in pm_jxy:
            pm_dx.append(pm_jxy[v1][0] - pm_jxy[u0][0])
            pm_dy.append(pm_jxy[v1][1] - pm_jxy[u0][1])

    union_edges = sorted(set(am_raw_cnt) | set(pm_raw_cnt))
    active_50 = [e for e in union_edges if max(am_raw_cnt[e], pm_raw_cnt[e]) >= 50]
    am_scale = 1.0 / max(1, len(am_tr))
    pm_scale = 1.0 / max(1, len(pm_trips))

    rel_shifts = []
    raw_vol_shifts = []
    for e in active_50:
        va, vp = am_raw_cnt[e], pm_raw_cnt[e]
        raw_vol_shifts.append(abs(vp - va) / max(va, vp))
        sa, sp = va * am_scale, vp * pm_scale
        rel_shifts.append(abs(sp - sa) / max(sa, sp))

    rel_shifts.sort()
    raw_vol_shifts.sort()
    arr_a = np.array([am_raw_cnt[e] for e in union_edges], dtype=float)
    arr_p = np.array([pm_raw_cnt[e] for e in union_edges], dtype=float)
    pearson_r = float(np.corrcoef(arr_a, arr_p)[0, 1]) if len(union_edges) > 2 else 1.0

    return {
        "am_simple_trips": len(am_tr),
        "pm_simple_trips": len(pm_trips),
        "pm_over_am_trip_ratio": round(len(pm_trips) / max(1, len(am_tr)), 4),
        "union_active_raw_edges": len(union_edges),
        "raw_edges_ge50_either_period": len(active_50),
        "raw_edge_flow_pearson_r": round(pearson_r, 4),
        "median_raw_volume_rel_change_ge50": round(raw_vol_shifts[len(raw_vol_shifts) // 2], 4) if raw_vol_shifts else 0.0,
        "pct_edges_ge50_with_25pct_share_shift": round(100.0 * sum(x >= 0.25 for x in rel_shifts) / max(1, len(rel_shifts)), 2),
        "pct_edges_ge50_with_50pct_share_shift": round(100.0 * sum(x >= 0.50 for x in rel_shifts) / max(1, len(rel_shifts)), 2),
        "am_mean_trip_vector_m": [round(float(np.mean(am_dx)), 1), round(float(np.mean(am_dy)), 1)] if am_dx else [0.0, 0.0],
        "pm_mean_trip_vector_m": [round(float(np.mean(pm_dx)), 1), round(float(np.mean(pm_dy)), 1)] if pm_dx else [0.0, 0.0],
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Exp 8B: Evening-Peak InTAS PathRisk audit + AM/PM tidal comparison.")
    p.add_argument("--data", type=Path, default=Path("outputs/exp8_intas_pm/clean_trips_pm_full.json.gz"))
    p.add_argument("--am-data", type=Path, default=Path("outputs/exp7_intas/clean_trips_full.json.gz"))
    p.add_argument("--out", type=Path, default=Path("outputs/exp8_intas_pm"))
    p.add_argument("--grids", type=int, nargs="+", default=[1500, 1000])
    p.add_argument("--mode", choices=["smoke", "full"], default="full")
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()

    t0 = time.perf_counter()
    args.out.mkdir(parents=True, exist_ok=True)
    with gzip.open(args.data, "rt", encoding="utf-8") as f:
        D = json.load(f)
    macro_edges, trips, jxy = D["macro_edges"], D["trips"], D["junction_xy"]

    # 1. Turn-level strictly lossless arterial contraction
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
            cid = e2c[seq[i]]
            cseq.append(cid)
            i += len(corridors[cid]["members"])
        ctrips.append(cseq)

    Q = len(ctrips)
    M = len(corridors)
    uniq = sorted(Counter(tuple(s) for s in ctrips).items())
    routes = [r for r, _ in uniq]
    f_true = np.array([c for _, c in uniq], dtype=np.int64)
    R = len(routes)
    link_cnt = Counter(e for s in ctrips for e in s)
    turn_cnt = Counter((a, b) for s in ctrips for a, b in zip(s, s[1:]))
    start_cnt = Counter(s[0] for s in ctrips)

    # 2. Unbiased stratified edge-disjoint pairs (10 per stratum for full, 2 for smoke)
    n_per_stratum = 2 if args.mode == "smoke" else 10
    min_link_flow = 200 if Q >= 3000 else max(15, int(0.02 * Q))
    min_co_flow = 30 if Q >= 3000 else max(5, int(0.005 * Q))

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
                        best = min(best, d + 1)
                        break
                    if v not in seen:
                        seen.add(v)
                        q.append((v, d + 1))
        return best

    hi_set = {e for e, c in link_cnt.items() if c >= min_link_flow}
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
        if all(len(v) >= n_per_stratum for v in picked.values()):
            break
        if a in used or b in used:
            continue
        if cc < min_co_flow or cc > 0.90 * min(link_cnt[a], link_cnt[b]):
            continue
        h = edge_hop(a, b)
        if h < 2:
            continue
        st = "Near_2_3" if h <= 3 else ("Mid_4_6" if h <= 6 else "Far_ge7")
        if len(picked[st]) < n_per_stratum:
            picked[st].append((a, b, h, cc))
            used.add(a); used.add(b)

    tasks = []
    idx = 0
    for st in ("Near_2_3", "Mid_4_6", "Far_ge7"):
        if len(picked[st]) < n_per_stratum:
            raise RuntimeError(f"Insufficient candidate pairs in {st}: got {len(picked[st])}/{n_per_stratum}")
        for (a, b, h, cc) in picked[st]:
            tasks.append((f"intas_pm_{idx:02d}", st, a, b, h, cc))
            idx += 1

    # 3. Absorbing Turn-Markov point estimates
    pr, pc, pv = [], [], []
    for (e1, e2), c in turn_cnt.items():
        pr.append(e1); pc.append(e2); pv.append(c / link_cnt[e1])
    P_mat = csr_matrix((pv, (pr, pc)), shape=(M, M))
    I_minus_P = (eye(M, format="csc") - P_mat.tocsc()).tolil()
    start_vec = np.zeros(M)
    for e, c in start_cnt.items():
        start_vec[e] = c

    hit_cache = {}
    def get_hit(target: int):
        if target not in hit_cache:
            A = I_minus_P.copy()
            A.rows[target] = [target]; A.data[target] = [1.0]
            rhs = np.zeros(M); rhs[target] = 1.0
            hit_cache[target] = spsolve(A.tocsc(), rhs)
        return hit_cache[target]

    markov_map = {}
    for _, _, a, b, _, _ in tasks:
        qa, qb = get_hit(a), get_hit(b)
        A = I_minus_P.copy()
        A.rows[a] = [a]; A.data[a] = [1.0]
        A.rows[b] = [b]; A.data[b] = [1.0]
        rhs = np.zeros(M); rhs[a] = qb[a]; rhs[b] = qa[b]
        qab = spsolve(A.tocsc(), rhs)
        markov_map[(a, b)] = 100.0 * float(np.dot(start_vec, qab)) / Q

    lk_groups = defaultdict(list)
    tr_groups = defaultdict(list)
    for j, r in enumerate(routes):
        for e in r:
            lk_groups[e].append(j)
        for t in zip(r, r[1:]):
            tr_groups[t].append(j)

    combined_rows = []
    summaries_by_grid = {}
    con_lens = sorted(len(s) for s in ctrips)

    for grid_m in args.grids:
        tg = time.perf_counter()
        def cell(jid):
            x, y = jxy[jid]
            return (int(math.floor(x / grid_m)), int(math.floor(y / grid_m)))

        od_groups = defaultdict(list)
        origins_set = set()
        for j, r in enumerate(routes):
            o_cell = cell(corridors[r[0]]["u"])
            d_cell = cell(corridors[r[-1]]["v"])
            origins_set.add(o_cell)
            od_groups[(o_cell, d_cell)].append(j)

        multi_route_trips = sum(
            int(f_true[j]) for js in od_groups.values() if len(js) >= 2 for j in js
        )
        od_rows = list(od_groups.values()) + list(lk_groups.values())
        tr_rows = od_rows + list(tr_groups.values())
        od_fixed, od_acols, od_A, od_b = exact_singleton_reduce(od_rows, f_true)
        tr_fixed, tr_acols, tr_A, tr_b = exact_singleton_reduce(tr_rows, f_true)

        print(
            f"\n[PM GRID {grid_m}m] zones={len(origins_set)} ODs={len(od_groups)} "
            f"(multi-route trips={100.0*multi_route_trips/Q:.1f}%) | "
            f"OD_LINK active={len(od_acols)}x{od_A.shape[0]} | "
            f"ANON_TURN active={len(tr_acols)}x{tr_A.shape[0]} | pairs={len(tasks)} | workers={args.workers}",
            flush=True,
        )

        G.clear()
        G.update({
            "grid_m": grid_m, "Q": Q, "routes": routes, "f_true": f_true,
            "link_cnt": link_cnt, "markov_map": markov_map,
            "od_rows": od_rows, "od_fixed": od_fixed, "od_acols": od_acols, "od_A": od_A, "od_b": od_b,
            "tr_rows": tr_rows, "tr_fixed": tr_fixed, "tr_acols": tr_acols, "tr_A": tr_A, "tr_b": tr_b,
            "tr_col_map": {j: i for i, j in enumerate(tr_acols)},
        })

        grid_rows = []
        done_cnt = 0
        with ProcessPoolExecutor(max_workers=min(args.workers, len(tasks))) as ex:
            futs = {ex.submit(eval_one_pair, tk): tk for tk in tasks}
            for fut in as_completed(futs):
                res_rows = fut.result()
                grid_rows.extend(res_rows)
                done_cnt += 1
                r0, r1, r2, r4 = res_rows[0], res_rows[1], res_rows[2], res_rows[4]
                print(
                    f"  [{grid_m}m {done_cnt:2d}/{len(tasks)}] {r0['pair_id']} {r0['stratum']:8s} hop={r0['hop']:2d} "
                    f"| true={r0['true_coexp_pp']:5.2f}% mk_err={r0['markov_err_pp']:+6.3f} "
                    f"| U: OD={r0['cert_upper_width_pp']:5.3f} -> TRN={r1['cert_upper_width_pp']:5.3f} "
                    f"-> W50({r2['active_windows']:2d}w)={r2['cert_upper_width_pp']:5.3f} "
                    f"-> W0({r4['active_windows']:2d}w)={r4['cert_upper_width_pp']:5.3f} "
                    f"| st={r2['status']}",
                    flush=True,
                )

        mode_order = ["OD_LINK", "ANON_TURN", "WIN32_k50", "WIN32_k10", "WIN32_k0"]
        grid_rows.sort(key=lambda r: (r["pair_id"], mode_order.index(r["mode"])))
        combined_rows.extend(grid_rows)

        cnodes = {c["u"] for c in corridors} | {c["v"] for c in corridors}
        meta = {
            "mode": args.mode,
            "n_trips": Q,
            "n_unique_routes": R,
            "n_contracted_nodes": len(cnodes),
            "n_contracted_links": M,
            "n_active_turns": len(turn_cnt),
            "median_arterial_links_per_trip": con_lens[len(con_lens) // 2] if con_lens else 0,
            "n_taz_origins": len(origins_set),
            "n_taz_ods": len(od_groups),
            "pct_trips_in_multiroute_ods": round(100.0 * multi_route_trips / max(1, Q), 2),
            "presolve_od_active_cols": len(od_acols),
            "presolve_turn_active_cols": len(tr_acols),
            "n_pairs": len(tasks),
            "grid_wall_s": round(time.perf_counter() - tg, 2),
        }
        summaries_by_grid[str(grid_m)] = summarize_grid(grid_rows, grid_m, meta)

    tidal_diag = compute_am_pm_tidal_diagnostics(args.am_data, macro_edges, trips, jxy)

    out_csv = args.out / f"exp8b_pm_intas_audit_{args.mode}.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(combined_rows[0].keys()))
        w.writeheader()
        w.writerows(combined_rows)

    full_summary = {
        "version": "exp8b_pm_evening_peak_1630_1730_legal_win32_multi_taz",
        "window_rule": "(a in w) ^ (b in w), length 3..5, top-32 blind by (-count, len, w)",
        "strict_censoring_enforced": True,
        "total_wall_s": round(time.perf_counter() - t0, 2),
        "tidal_comparison_vs_am": tidal_diag,
        "grids": summaries_by_grid,
    }
    out_json = args.out / f"exp8b_pm_summary_{args.mode}.json"
    out_json.write_text(json.dumps(full_summary, indent=2), encoding="utf-8")
    print(json.dumps(full_summary, indent=2), flush=True)
    print(f"[DONE] Saved {out_csv} and {out_json}", flush=True)


if __name__ == "__main__":
    main()
