"""Lightweight Primal Lower-Bound Witness Generator (v2) with Exact Sparse Fraction Audit.
Upgrades from Step 1:
  - Strongly prefers strictly positive reference columns (f0 > 0) as pivots in sparse RREF
    so zero-reference non-basic columns stay free and nonnegative.
  - Uses exact Fraction.limit_denominator(10^6 / 10^12) instead of coarse integer rounding,
    resolving the Winnipeg/h001 rounding failure while maintaining 100% exact zero-residual audit.
"""
from collections import defaultdict
from fractions import Fraction
import time, warnings
import numpy as np
from scipy.optimize import linprog, OptimizeWarning
from scipy.sparse import csc_matrix
from precision import D, rat, unrat
from traffic_core import require


def extract_near_opt_paths_od_link(g, a, b, sign, lam, rc_tol=1e-3, max_paths_per_od=4):
    """Extract near-zero reduced-cost paths per OD under (sign, lam)."""
    e_cost = [-float(lam[e]) for e in range(g.n.m)]
    r_term = float(sign)
    extracted = []
    for i, origin, terms, order, adj, _ in g.groups['full']:
        has_a = has_b = False
        for lst in adj.values():
            for e, _ in lst:
                if e == a: has_a = True
                elif e == b: has_b = True
        if not (has_a and has_b):
            dist = {origin: 0.0}; bp = {}
            for u in order:
                val = dist.pop(u, None)
                if val is None: continue
                for e, v in adj.get(u, ()):
                    cand = val + e_cost[e]
                    if v not in dist or cand > dist[v]:
                        dist[v] = cand; bp[v] = (u, e)
            for u in terms:
                pe = []; cur = u
                while cur in bp:
                    pu, e = bp[cur]; pe.append(e); cur = pu
                pe.reverse()
                extracted.append((i, tuple(pe)))
        else:
            fwd = {origin: {0: 0.0}}
            inc = defaultdict(list)
            for u in order:
                layer = fwd.get(u)
                if not layer: continue
                for bits, val in layer.items():
                    for e, v in adj.get(u, ()):
                        nb = bits | (1 if e == a else 0) | (2 if e == b else 0)
                        cand = val + e_cost[e]
                        inc[(v, nb)].append((u, bits, e, cand))
                        nl = fwd.setdefault(v, {})
                        if nb not in nl or cand > nl[nb]:
                            nl[nb] = cand
            for u in terms:
                layer = fwd.get(u, {})
                if not layer: continue
                best_t = max(val + (r_term if bits == 3 else 0.0) for bits, val in layer.items())
                found_od = []; stack = []
                for bits, val in layer.items():
                    slack = best_t - (val + (r_term if bits == 3 else 0.0))
                    if slack <= rc_tol:
                        stack.append((u, bits, slack, ()))
                while stack and len(found_od) < max_paths_per_od:
                    cu, cb, csl, p_rev = stack.pop()
                    if cu == origin and cb == 0:
                        found_od.append(tuple(reversed(p_rev)))
                        continue
                    v_cu = fwd[cu][cb]
                    for pu, pb, e, cand in inc.get((cu, cb), ()):
                        nsl = csl + (v_cu - cand)
                        if nsl <= rc_tol:
                            stack.append((pu, pb, nsl, p_rev + (e,)))
                for p in found_od:
                    extracted.append((i, p))
    return extracted


def sparse_rationalize_null(A_sub, d_float, lbs_int, r_vec, Q, tol=1e-9, max_nc=650):
    """Convert float solution d_float of A_sub @ d = 0, d >= -f0 into an EXACT Fraction witness
    satisfying A_sub @ d_rat == 0 and f0 + d_rat >= 0 identically."""
    nz = np.flatnonzero(np.abs(d_float) > tol)
    if len(nz) == 0:
        return {}, Fraction(0), True
    nc = len(nz)
    if nc > max_nc:
        return None, None, False
    subA = A_sub[:, nz].tocsr()
    active_rows = np.flatnonzero(np.diff(subA.indptr) > 0)
    srows = []
    for r in active_rows:
        s, e = subA.indptr[r], subA.indptr[r + 1]
        row_d = {int(c): Fraction(int(round(v))) for c, v in zip(subA.indices[s:e], subA.data[s:e]) if v != 0}
        if row_d:
            srows.append(row_d)

    is_zero_ref = [int(lbs_int[nz[c]]) == 0 for c in range(nc)]
    piv_rows = []
    piv_cols = set()
    rem_rows = set(range(len(srows)))
    col_to_rows = defaultdict(set)
    for ri, rd in enumerate(srows):
        for c in rd:
            col_to_rows[c].add(ri)

    while rem_rows:
        best_r = None; best_len = 10**9
        for ri in rem_rows:
            L = len(srows[ri])
            if L == 0:
                continue
            if L < best_len:
                best_len = L; best_r = ri
                if L == 1: break
        if best_r is None:
            break
        rd = srows[best_r]
        pc = min(rd.keys(), key=lambda c: (1 if is_zero_ref[c] else 0, len(col_to_rows[c])))
        pv = rd[pc]
        if pv != 1:
            for c in list(rd.keys()):
                rd[c] /= pv
        rem_rows.discard(best_r)
        for c in rd:
            col_to_rows[c].discard(best_r)
        for ri in list(col_to_rows[pc]):
            target = srows[ri]
            fac = target.pop(pc)
            col_to_rows[pc].discard(ri)
            for c, val in rd.items():
                if c == pc: continue
                nv = target.get(c, Fraction(0)) - fac * val
                if nv == 0:
                    if c in target:
                        del target[c]
                        col_to_rows[c].discard(ri)
                else:
                    target[c] = nv
                    col_to_rows[c].add(ri)
        piv_rows.append((pc, rd))
        piv_cols.add(pc)

    for idx in range(len(piv_rows) - 1, -1, -1):
        pc, rd = piv_rows[idx]
        for j in range(idx):
            _, rd2 = piv_rows[j]
            if pc in rd2:
                fac = rd2.pop(pc)
                for c, val in rd.items():
                    if c == pc: continue
                    nv = rd2.get(c, Fraction(0)) - fac * val
                    if nv == 0:
                        rd2.pop(c, None)
                    else:
                        rd2[c] = nv

    free_c = [c for c in range(nc) if c not in piv_cols]
    if not free_c:
        return {}, Fraction(0), True

    for max_den in (10**6, 10**12):
        d_rat = [Fraction(0)] * nc
        for c in free_c:
            raw_v = float(d_float[nz[c]]) * Q / 1e6
            if is_zero_ref[c] and raw_v < 0.0:
                raw_v = 0.0
            d_rat[c] = Fraction(raw_v).limit_denominator(max_den)
        for pc, rd in piv_rows:
            d_rat[pc] = -sum(val * d_rat[c] for c, val in rd.items() if c != pc)

        bad_zero_piv = False
        alpha = Fraction(1)
        for c in range(nc):
            f0_c = Fraction(int(lbs_int[nz[c]]))
            if f0_c + d_rat[c] < 0:
                if f0_c == 0:
                    bad_zero_piv = True
                    break
                cand = f0_c / (-d_rat[c])
                if cand < alpha:
                    alpha = cand
        if bad_zero_piv:
            continue
        d_rat = [v * alpha for v in d_rat]
        eq_ok = True
        for r in active_rows:
            s, e = subA.indptr[r], subA.indptr[r + 1]
            if sum(Fraction(int(round(v))) * d_rat[int(c)] for c, v in zip(subA.indices[s:e], subA.data[s:e])) != 0:
                eq_ok = False
                break
        if not eq_ok:
            continue
        if all(Fraction(int(lbs_int[nz[c]])) + d_rat[c] >= 0 for c in range(nc)):
            delta_r = sum(Fraction(int(round(r_vec[nz[c]]))) * d_rat[c] for c in range(nc))
            return {int(nz[c]): d_rat[c] for c in range(nc) if d_rat[c] != 0}, delta_r, True
    return None, None, False


def run_primal_witness_od_link(n, g, ref_paths, c_price, Q, a, b, lam_max, lam_min, lp_time=15.0):
    """Build small reduced-cost path pool, solve sparsity-regularized deviation LP,
    and certify an exact rational lower bound witness."""
    st = time.monotonic()
    lam_price = (10240.0 / D) * np.array(c_price, dtype=float)
    pool_set = {(k, p) for k, p, _ in ref_paths}
    for sgn, lam_u in ((1, lam_max), (-1, lam_min), (-1, lam_price), (1, lam_price)):
        for k, p in extract_near_opt_paths_od_link(g, a, b, sgn, lam_u, rc_tol=1e-3, max_paths_per_od=4):
            pool_set.add((k, p))
    pool_ref_map = {(k, p): int(f) for k, p, f in ref_paths}
    pool = sorted(pool_set)

    by_od = defaultdict(list)
    for idx, (k, p) in enumerate(pool):
        by_od[(k, int(n.v[p[-1]]))].append(idx)
    free_cols = [idx for idxs in by_od.values() if len(idxs) >= 2 for idx in idxs]

    if not free_cols:
        return dict(exact_lower_pp=rat(Fraction(0)), float_lower_pp=0.0, rational_ok=True,
                    pool_paths=len(pool), free_cols=0, nnz_max=0, nnz_min=0,
                    seconds=round(time.monotonic() - st, 4)), dict(max_witness=[], min_witness=[])

    sub_od_map = {}; sub_link_map = {}
    rows = []; cols = []; vals = []
    r_vec = np.zeros(len(free_cols), dtype=float)
    is_new = np.zeros(len(free_cols), dtype=float)
    SCALE_F = 1e6 / Q
    lbs = []; lbs_int = []
    for ci, pidx in enumerate(free_cols):
        k, p = pool[pidx]
        f0 = pool_ref_map.get((k, p), 0)
        lbs_int.append(f0)
        lbs.append(-f0 * SCALE_F)
        if f0 == 0: is_new[ci] = 1.0
        if a in p and b in p: r_vec[ci] = 1.0
        ro = sub_od_map.setdefault((k, int(n.v[p[-1]])), len(sub_od_map))
        rows.append(ro); cols.append(ci); vals.append(1.0)
        for e in p:
            rl = sub_link_map.setdefault(e, len(sub_link_map))
            rows.append(-1 - rl); cols.append(ci); vals.append(1.0)
    n_od_s = len(sub_od_map); n_lk_s = len(sub_link_map)
    rows = [r if r >= 0 else n_od_s + (-1 - r) for r in rows]
    A_sub = csc_matrix((vals, (rows, cols)), shape=(n_od_s + n_lk_s, len(free_cols)))
    b_zero = np.zeros(n_od_s + n_lk_s, dtype=float)

    with warnings.catch_warnings():
        warnings.simplefilter('ignore', OptimizeWarning)
        res_max = linprog(-r_vec + 1e-6 * is_new, A_eq=A_sub, b_eq=b_zero,
                          bounds=[(lb, None) for lb in lbs], method='highs-ds',
                          options={'presolve': False, 'time_limit': lp_time, 'threads': 1})
        res_min = linprog(r_vec + 1e-6 * is_new, A_eq=A_sub, b_eq=b_zero,
                          bounds=[(lb, None) for lb in lbs], method='highs-ds',
                          options={'presolve': False, 'time_limit': lp_time, 'threads': 1})

    if not (res_max.success and res_min.success):
        return dict(exact_lower_pp=rat(Fraction(0)), float_lower_pp=0.0, rational_ok=False,
                    pool_paths=len(pool), free_cols=len(free_cols), nnz_max=0, nnz_min=0,
                    seconds=round(time.monotonic() - st, 4)), dict(max_witness=[], min_witness=[])

    float_w = max(0.0, float(r_vec @ (res_max.x - res_min.x)) * 100.0 / 1e6)
    dm_max, dr_max, ok_max = sparse_rationalize_null(A_sub, res_max.x, lbs_int, r_vec, Q)
    dm_min, dr_min, ok_min = sparse_rationalize_null(A_sub, res_min.x, lbs_int, r_vec, Q)
    use_max = bool(ok_max and dr_max >= 0)
    use_min = bool(ok_min and dr_min <= 0)
    if not use_max:
        dm_max, dr_max = {}, Fraction(0)
    if not use_min:
        dm_min, dr_min = {}, Fraction(0)
    if (ok_max or ok_min) and (dr_max - dr_min) >= 0:
        ex_w = Fraction(100 * (dr_max - dr_min), int(Q))
        max_w = [[int(pool[free_cols[ci]][0]), list(pool[free_cols[ci]][1]), rat(val)] for ci, val in sorted(dm_max.items())]
        min_w = [[int(pool[free_cols[ci]][0]), list(pool[free_cols[ci]][1]), rat(val)] for ci, val in sorted(dm_min.items())]
        ok_rat = bool(ok_max and ok_min) or (ex_w > 0)
    else:
        ex_w = Fraction(0)
        max_w = []; min_w = []
        ok_rat = False

    return dict(
        exact_lower_pp=rat(ex_w),
        float_lower_pp=float_w,
        rational_ok=ok_rat,
        pool_paths=len(pool),
        free_cols=len(free_cols),
        nnz_max=len(max_w),
        nnz_min=len(min_w),
        seconds=round(time.monotonic() - st, 4),
    ), dict(max_witness=max_w, min_witness=min_w)


def audit_ref_paths_conservation(n, ref_paths, q_int, x_int, dag_edge_sets=None):
    """Independently audit that ref_paths is a 100% nonnegative simple-DAG path decomposition
    whose OD and aggregate link sums match (q_int, x_int) identically."""
    q_got = np.zeros_like(q_int)
    x_got = np.zeros_like(x_int)
    seen = set()
    for k, p, f in ref_paths:
        k = int(k); f = int(f); pt = tuple(int(e) for e in p)
        require(f > 0 and len(pt) > 0, 'invalid ref path flow/len')
        require((k, pt) not in seen, 'duplicate ref_paths entry')
        seen.add((k, pt))
        require(int(n.u[pt[0]]) == int(n.origins[k]), 'ref path origin mismatch')
        require(all(int(n.v[e1]) == int(n.u[e2]) for e1, e2 in zip(pt, pt[1:])), 'ref path disconnected')
        if dag_edge_sets is not None:
            allowed = dag_edge_sets[k]
            require(all(e in allowed for e in pt), 'ref path outside frozen DAG')
        q_got[int(n.origins[k]), int(n.v[pt[-1]])] += f
        for e in pt:
            x_got[e] += f
    require(np.array_equal(q_got, q_int), 'ref_paths OD conservation mismatch')
    require(np.array_equal(x_got, x_int), 'ref_paths link conservation mismatch')
    return True


def verify_exact_rational_witness_od_link(n, ref_paths, Q, a, b, artifact, saved_lower_rat,
                                          dag_edge_sets=None, q_int=None, x_int=None):
    """Independent exact Fraction verification of primal witness (d_max, d_min):
    - Audits ref_paths conservation against (q_int, x_int) when x_int is supplied.
    - Rejects duplicate (k, p) keys (closes duplicate-key negative-flow forgery exploit!).
    - Verifies simple vertex path, origin match, positive OD destination, frozen origin DAG-arc
      membership, exact f_ref + d >= 0, exact zero OD/link balance, and exact risk width."""
    if q_int is not None and x_int is not None:
        audit_ref_paths_conservation(n, ref_paths, q_int, x_int, dag_edge_sets=dag_edge_sets)
    ref_map = {}
    for k, p, f in ref_paths:
        key = (int(k), tuple(int(e) for e in p))
        require(key not in ref_map, 'duplicate key in ref_paths')
        ref_map[key] = Fraction(int(f))

    def check_side(w_list):
        od_bal = defaultdict(Fraction)
        link_bal = defaultdict(Fraction)
        dr = Fraction(0)
        seen_keys = set()
        for k, p_list, val_r in w_list:
            k = int(k)
            p = tuple(int(e) for e in p_list)
            key = (k, p)
            require(key not in seen_keys, f'duplicate witness path key {key} forbidden')
            seen_keys.add(key)
            d_val = unrat(val_r)
            require(len(p) > 0 and len(p) == len(set(p)), 'non-simple witness path')
            require(int(n.u[p[0]]) == int(n.origins[k]), 'witness path origin mismatch')
            require(all(int(n.v[e1]) == int(n.u[e2]) for e1, e2 in zip(p, p[1:])), 'witness path disconnected')
            verts = [int(n.u[p[0]])] + [int(n.v[e]) for e in p]
            require(len(verts) == len(set(verts)), 'witness path repeats vertex')
            if dag_edge_sets is not None:
                allowed = dag_edge_sets[k]
                require(all(e in allowed for e in p), f'witness path uses non-DAG arc for origin {k}')
            dest = int(n.v[p[-1]])
            if q_int is not None:
                require(dest < q_int.shape[1] and int(q_int[int(n.origins[k]), dest]) > 0, 'witness dest has zero OD demand')
            f0 = ref_map.get(key, Fraction(0))
            require(f0 + d_val >= 0, 'negative rational witness path flow')
            od_bal[(k, dest)] += d_val
            for e in p:
                link_bal[e] += d_val
            if a in p and b in p:
                dr += d_val
        require(all(v == 0 for v in od_bal.values()), 'witness OD balance nonzero')
        require(all(v == 0 for v in link_bal.values()), 'witness link balance nonzero')
        return dr

    dr_max = check_side(artifact['max_witness'])
    dr_min = check_side(artifact['min_witness'])
    width = Fraction(100 * (dr_max - dr_min), int(Q))
    require(width == unrat(saved_lower_rat), f'witness exact width mismatch: {width} vs {unrat(saved_lower_rat)}')
    return True
