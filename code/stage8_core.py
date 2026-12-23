"""Stage 8 Core: Multi-network holdout preparation, exact quantized OD_LINK & ANON_TURN
observations, and exact-integer full-DAG certificate stack:
  Frechet -> 7A Global Price -> 7B OD-Localized Price -> 7C-0 Signed-OD Price
  -> 7C-1 Link-Dual Proximal Bundle (OD_LINK) -> Exact PairLP (OD_LINK Ground Truth)
  -> 8-Turn Link+Turn Proximal Bundle (ANON_TURN Line-Graph DP).
"""
from collections import defaultdict
from fractions import Fraction
import time
import numpy as np
from traffic_core import Network, solve, require
from risk_lp import dag_arcs, DAGObservation, PairLP, observe_gap
from precision import UNIT, D, rounding, audit, full_graph, price_info, rat, unrat
from od_certificate import od_weights

CERT_SCALE = 10**9
K_GRID = (0, 1024, 10240, 102400, 1024000, 10240000, 102400000)


def solve_prox_qp(G, e_err, mu):
    """Dual simplex QP for aggregated quadratic proximal bundle (K <= 45):
      min_{alpha in simplex} (1/(2*mu)) ||G^T alpha||_2^2 + e_err^T alpha
    Deterministic Frank-Wolfe with exact line search; zero external LP calls."""
    K = len(e_err)
    if K == 1:
        d = -(1.0 / mu) * G[0]
        return d, float(np.dot(G[0], d) - e_err[0])
    M = (G @ G.T) / mu
    alpha = np.zeros(K, dtype=float)
    alpha[int(np.argmin(e_err))] = 1.0
    for _ in range(300):
        grad = M @ alpha + e_err
        j = int(np.argmin(grad))
        diff = -alpha.copy()
        diff[j] += 1.0
        gap = float(-np.dot(grad, diff))
        if gap <= 1e-13 * max(1.0, abs(float(np.dot(grad, alpha)))):
            break
        denom = float(diff @ M @ diff)
        step = 1.0 if denom <= 1e-22 else min(1.0, max(0.0, gap / denom))
        alpha += step * diff
    g_agg = alpha @ G
    d = -(1.0 / mu) * g_agg
    model_diff = float(-(np.dot(g_agg, g_agg) / mu + np.dot(alpha, e_err)))
    return d, model_diff


def decomp_paths_and_turns(n, q_int, oo, ee, w_int):
    """Exact integer path decomposition of audited origin-arc flows w_int on the DAG.
    Guarantees 100% consistent exact integer ANON_TURN counts (f_ref is feasible)."""
    paths = []
    turns = defaultdict(int)
    by_o = defaultdict(list)
    for k, e, f in zip(oo.tolist(), ee.tolist(), w_int.tolist()):
        if f > 0:
            by_o[k].append((e, f))
    for k, o0 in enumerate(n.origins):
        o = int(o0)
        adj = defaultdict(list)
        for e, f in by_o[k]:
            adj[int(n.u[e])].append([e, int(n.v[e]), f])
        rem = {int(j): int(q_int[o, j]) for j in np.flatnonzero(q_int[o] > 0)}
        while any(v > 0 for v in rem.values()):
            stack = [(o, [], None)]
            vis = set()
            found = None
            while stack:
                u, pe, bot = stack.pop()
                if rem.get(u, 0) > 0 and pe:
                    found = (u, pe, min(bot, rem[u]))
                    break
                if u in vis:
                    continue
                vis.add(u)
                for item in adj[u]:
                    e, v, f = item
                    if f > 0:
                        stack.append((v, pe + [item], f if bot is None else min(bot, f)))
            require(found is not None, f'path decomposition failed for origin {k}')
            u, pe, fs = found
            rem[u] -= fs
            edges_p = []
            for item in pe:
                item[2] -= fs
                edges_p.append(item[0])
            for e1, e2 in zip(edges_p, edges_p[1:]):
                turns[(e1, e2)] += fs
            paths.append((k, tuple(edges_p), fs))
        for lst in adj.values():
            for _, _, f in lst:
                require(f == 0, f'leftover arc flow after decomposition on origin {k}')
    link_chk = np.zeros(n.m, dtype=np.int64)
    for _, p, fs in paths:
        for e in p:
            link_chk[e] += fs
    x_exp = np.zeros(n.m, dtype=np.int64)
    np.add.at(x_exp, ee, w_int)
    require(np.array_equal(link_chk, x_exp), 'decomposed paths link sum mismatch')
    return paths, dict(turns)


def prepare_network(data_root, net_name, ue_gap=1e-6, ue_accept=5e-6, max_iter=4000, lp_time=120.0):
    """Obtain audited near-UE link flow, fit origin DAG, and quantize exactly at UNIT=2^30."""
    st = time.monotonic()
    n = Network(data_root, net_name)
    source = None
    x_raw = None
    ue_iters = 0
    raw_gap = None

    ref = n.reference()
    if ref is not None:
        rx, rc = ref
        mt = observe_gap(n, rx)
        err = float(np.max(np.abs(rc - n.costs(rx)) / np.maximum(1.0, np.abs(rc))))
        if -1e-9 <= mt['relative_gap'] <= ue_gap and mt['balance_error'] <= max(1e-6, 1e-9 * n.demand) and err <= 1e-6:
            source = 'reference_flow'
            x_raw = np.asarray(rx, dtype=float)
            raw_gap = float(max(0.0, mt['relative_gap']))

    if x_raw is None:
        x_sol, sm = solve(n, n.qoff, target=ue_gap, max_iter=max_iter, method='bfw')
        require(sm['relative_gap'] <= ue_accept, f'{net_name} UE gap {sm["relative_gap"]} exceeds accept {ue_accept}')
        source = 'bfw_solve'
        x_raw = np.asarray(x_sol, dtype=float)
        ue_iters = int(sm['iterations'])
        raw_gap = float(max(0.0, sm['relative_gap']))

    oo, ee, dist = dag_arcs(n, x_raw, n.costs(x_raw))
    obs = DAGObservation(n, x_raw, oo, ee, dist)
    f_flow, fm = obs.feasible(lp_time=lp_time)
    fit_mode = 'feasible_lp'
    if f_flow is None:
        f_flow, fm = obs.projection(lp_time=lp_time)
        fit_mode = 'projection_lp'
    require(f_flow is not None, f'{net_name} DAG fit failed: {fm}')

    q_int = np.rint(n.qoff * UNIT).astype(np.int64)
    w_int, rd = rounding(n, q_int, oo, ee, dist, np.maximum(0.0, f_flow))
    x_int = audit(n, q_int, oo, ee, dist, w_int)
    drift = float(np.abs(x_int / UNIT - x_raw).sum() / max(1.0, x_raw.sum()))
    require(drift <= 1e-4, f'{net_name} quantized link drift {drift:.3e} > 1e-4')

    final_mt = observe_gap(n, x_int / UNIT)
    g = full_graph(n, q_int, oo, ee, dist, x_int)
    c_price, shortest, S = price_info(n, g, q_int, x_int)
    weights = od_weights(n, q_int)
    Q = int(q_int.sum())
    ref_paths, anon_turns = decomp_paths_and_turns(n, q_int, oo, ee, w_int)

    meta = dict(
        network=net_name,
        nodes=n.n,
        links=n.m,
        zones=n.z,
        origins=n.nr,
        positive_od_pairs=len(weights),
        positive_links=int(np.count_nonzero(x_int > 0)),
        positive_anon_turns=len(anon_turns),
        reference_paths=len(ref_paths),
        full_dag_routes=int(g.counts['full']),
        full_dag_arcs=int(sum(len(v) for _, _, _, _, adj, _ in g.groups['full'] for v in adj.values())),
        Q=Q,
        source=source,
        fit_mode=fit_mode,
        ue_iterations=ue_iters,
        raw_gap=raw_gap,
        final_gap=float(max(0.0, final_mt['relative_gap'])),
        quant_link_rel_l1=drift,
        price_slack=str(S),
        normalized_price_slack=float(S / (Q * 1e9)),
        prep_seconds=round(time.monotonic() - st, 3),
    )
    snap = dict(q=q_int, x=x_int, oo=oo, ee=ee, d=dist, w=w_int)
    return n, snap, g, c_price, shortest, S, Q, weights, ref_paths, anon_turns, meta


def select_holdout_pairs(n, snap, ref_paths, excluded_pairs, per_cohort=6, seed=20261231):
    """Deterministic, pre-registered stratified selection with ZERO overlap against excluded_pairs.
    Cohort 1 (active_cotrav): non-local pairs co-occurring >=2 edges apart on positive-flow equilibrium paths.
    Cohort 2 (dag_only_cotrav): non-local DAG co-traversable pairs not in Cohort 1 or excluded_pairs.
    """
    q_int, x_int, oo, ee, dist, w_int = snap['q'], snap['x'], snap['oo'], snap['ee'], snap['d'], snap['w']
    Q = int(q_int.sum())
    obs_q = DAGObservation(n, x_int / UNIT, oo, ee, dist, base_flow=w_int / UNIT)
    rng = np.random.default_rng(seed)

    co_vol = defaultdict(int)
    for _, p, fs in ref_paths:
        L = len(p)
        for i1 in range(L):
            e1 = p[i1]
            for i2 in range(i1 + 2, L):
                e2 = p[i2]
                if n.v[e1] != n.u[e2] and n.v[e2] != n.u[e1]:
                    key = (e1, e2) if e1 < e2 else (e2, e1)
                    if key not in excluded_pairs:
                        co_vol[key] += fs

    active_sorted = sorted(co_vol.items(), key=lambda kv: (-kv[1], kv[0]))
    chosen = []
    chosen_set = set()

    if active_sorted:
        k_need = min(per_cohort, len(active_sorted))
        if len(active_sorted) <= k_need:
            picks = [kv[0] for kv in active_sorted]
        else:
            picks = []
            buckets = np.array_split(np.arange(len(active_sorted)), min(3, k_need))
            base_take = k_need // len(buckets)
            rem_take = k_need % len(buckets)
            for bi, idx_arr in enumerate(buckets):
                take = base_take + (1 if bi < rem_take else 0)
                sub = rng.choice(idx_arr, size=min(take, len(idx_arr)), replace=False)
                for idx in sorted(sub.tolist()):
                    picks.append(active_sorted[idx][0])
        for a, b in picks:
            exp = obs_q.expansion_order(a, b)
            require(bool(exp), 'active pair must be DAG co-traversable')
            chosen.append(dict(cohort='active_cotrav', a=int(a), b=int(b),
                               active_ref_vol_pp=float(100 * co_vol[(a, b)] / Q),
                               expand_origins=len(exp)))
            chosen_set.add((a, b))

    active_all_set = set(co_vol.keys())
    pos_edges = np.flatnonzero(x_int > 0)
    orig_edges = [set(ee[(oo == k) & (x_int[ee] > 0)].tolist()) for k in range(n.nr)]
    e2o = defaultdict(set)
    for k, es in enumerate(orig_edges):
        for e in es:
            e2o[e].add(k)

    dag_only = []
    for min_share in (0.002, 0.0):
        pool = [int(e) for e in pos_edges if x_int[e] >= min_share * Q]
        if len(pool) < 2:
            continue
        attempts = 0
        max_attempts = 8000
        seen_try = set()
        while len(dag_only) < per_cohort and attempts < max_attempts:
            attempts += 1
            e1 = int(pool[rng.integers(len(pool))])
            e2 = int(pool[rng.integers(len(pool))])
            if e1 == e2:
                continue
            a, b = (e1, e2) if e1 < e2 else (e2, e1)
            if (a, b) in seen_try or (a, b) in excluded_pairs or (a, b) in chosen_set or (a, b) in active_all_set:
                continue
            seen_try.add((a, b))
            if n.v[a] == n.u[b] or n.v[b] == n.u[a]:
                continue
            if not (e2o[a] & e2o[b]):
                continue
            exp = obs_q.expansion_order(a, b)
            if exp:
                dag_only.append(dict(cohort='dag_only_cotrav', a=a, b=b,
                                     active_ref_vol_pp=0.0, expand_origins=len(exp)))
                chosen_set.add((a, b))
        if len(dag_only) >= per_cohort:
            break

    chosen.extend(dag_only)
    for idx, item in enumerate(chosen):
        item['pair_id'] = f'h{idx:03d}'
        require((item['a'], item['b']) not in excluded_pairs, 'holdout overlap with prior discovery pairs!')
    stats = dict(
        excluded_prior_count=len(excluded_pairs),
        active_nonlocal_pool=len(active_sorted),
        selected_active=sum(1 for c in chosen if c['cohort'] == 'active_cotrav'),
        selected_dag_only=sum(1 for c in chosen if c['cohort'] == 'dag_only_cotrav'),
        selected_total=len(chosen),
    )
    return chosen, stats


def frechet_bound(x_int, Q, a, b, threshold):
    xa, xb = int(x_int[a]), int(x_int[b])
    lo = max(0, xa + xb - int(Q))
    hi = min(xa, xb)
    raw = Fraction(100 * (hi - lo), int(Q))
    status = 'exact_zero' if raw == 0 else ('certified_below_threshold' if raw < threshold else 'not_resolved_at_threshold')
    return dict(upper=rat(raw), lo_pp=rat(Fraction(100 * lo, int(Q))), hi_pp=rat(Fraction(100 * hi, int(Q))), conclusion=status)


def exact_od_link_dp(g, a, b, sign, lam_int, scale):
    """Exact Python-int full-DAG DP for OD_LINK:
      score_od = max_{p in P_od} [sign * scale * r(p) - sum_{e in p} lam_int[e]]
    sign = +1 bounds +max R(f); sign = -1 bounds -min R(f)."""
    e_cost = [-int(v) for v in lam_int]
    r_term = int(sign) * int(scale)
    scores = {}
    states = transitions = 0
    for i, origin, terms, order, adj, _ in g.groups['full']:
        has_a = has_b = False
        for lst in adj.values():
            for e, _ in lst:
                if e == a: has_a = True
                elif e == b: has_b = True
        if not (has_a and has_b):
            dist = {origin: 0}
            for u in order:
                val = dist.pop(u, None)
                if val is None:
                    continue
                states += 1
                if u in terms:
                    scores[(i, u)] = val
                for e, v in adj.get(u, ()):
                    transitions += 1
                    cand = val + e_cost[e]
                    if v not in dist or cand > dist[v]:
                        dist[v] = cand
            require(not dist, 'incomplete single-state exact DP')
        else:
            layers = {origin: {0: 0}}
            for u in order:
                layer = layers.pop(u, None)
                if not layer:
                    continue
                states += len(layer)
                for bits, val in layer.items():
                    if u in terms:
                        key = (i, u)
                        tot = val + (r_term if bits == 3 else 0)
                        if key not in scores or tot > scores[key]:
                            scores[key] = tot
                    for e, v in adj.get(u, ()):
                        transitions += 1
                        nb = bits | (1 if e == a else 0) | (2 if e == b else 0)
                        cand = val + e_cost[e]
                        nl = layers.setdefault(v, {})
                        if nb not in nl or cand > nl[nb]:
                            nl[nb] = cand
            require(not layers, 'incomplete 2-bit exact DP')
    return scores, dict(states=states, transitions=transitions)


def evaluate_price_tiers(g, c_price, shortest, S, Q, weights, a, b, threshold):
    """Evaluate 7A (Global Price), 7B (OD-Localized Price), and 7C-0 (Signed-OD Price)
    on universal slope grid K_GRID with empty donor cert (y=0, pure OD_LINK)."""
    st = time.monotonic()
    sides = {}
    dp_calls = 0
    for side, sign in (('max', 1), ('min', -1)):
        rows = []
        for k in K_GRID:
            lam_k = [int(k) * int(ce) for ce in c_price]
            raw_sc, _ = exact_od_link_dp(g, a, b, sign, lam_k, D)
            dp_calls += 1
            require(raw_sc.keys() == weights.keys(), 'OD mismatch in price grid')
            scores = {ij: raw_sc[ij] + int(k) * int(shortest[ij]) for ij in weights}
            rmax = max(0, max(scores.values()))
            w_clip = sum(weights[ij] * max(0, r) for ij, r in scores.items())
            w_sign = sum(weights[ij] * r for ij, r in scores.items())
            gap = Fraction(100 * int(k) * int(S), D * int(Q))
            g_int = Fraction(100 * rmax, D)
            c_int = Fraction(100 * w_clip, D * int(Q))
            s_int = Fraction(100 * w_sign, D * int(Q))
            rows.append(dict(
                k=int(k),
                global_bound=rat(g_int + gap),
                od_bound=rat(c_int + gap),
                signed_bound=rat(s_int + gap),
                global_int=rat(g_int),
                od_int=rat(c_int),
                signed_int=rat(s_int),
                gap=rat(gap),
            ))
        sides[side] = rows

    def pick(field, int_field):
        bmax = min(sides['max'], key=lambda r: (unrat(r[field]), r['k']))
        bmin = min(sides['min'], key=lambda r: (unrat(r[field]), r['k']))
        raw = unrat(bmax[field]) + unrat(bmin[field])
        require(raw >= 0, f'negative price bound {field}')
        upper = min(Fraction(100), raw)
        status = 'exact_zero' if upper == 0 else ('certified_below_threshold' if upper < threshold else 'not_resolved_at_threshold')
        return dict(
            upper=rat(upper),
            unclipped_upper=rat(raw),
            intercept=rat(unrat(bmax[int_field]) + unrat(bmin[int_field])),
            gap=rat(unrat(bmax['gap']) + unrat(bmin['gap'])),
            k_max=bmax['k'],
            k_min=bmin['k'],
            conclusion=status,
        )

    m7a = pick('global_bound', 'global_int')
    m7b = pick('od_bound', 'od_int')
    m7c0 = pick('signed_bound', 'signed_int')
    require(unrat(m7c0['upper']) <= unrat(m7b['upper']) <= unrat(m7a['upper']), '7A/7B/7C0 dominance failed')
    elapsed = time.monotonic() - st
    for m in (m7a, m7b, m7c0):
        m['dp_calls'] = dp_calls
        m['seconds'] = round(elapsed, 4)
    return m7a, m7b, m7c0


def eval_od_link_oracle(g, a, b, sign, lam, weights, b_full, Q):
    """Float subgradient oracle for OD_LINK:
      F_sign(lam) = b_full^T lam + sum_od (q_od/Q) max_{p in P_od} [sign*r(p) - lam^T A(p)]
    Returns (f_val, g_lam = b_full - flow)."""
    m = g.n.m
    e_cost = [-float(lam[e]) for e in range(m)]
    flow = np.zeros(m, dtype=float)
    val_sum = 0.0
    r_term = float(sign)

    for i, origin, terms, order, adj, _ in g.groups['full']:
        has_a = has_b = False
        for lst in adj.values():
            for e, _ in lst:
                if e == a: has_a = True
                elif e == b: has_b = True
        if not (has_a and has_b):
            dist = {origin: 0.0}
            bp = {}
            for u in order:
                val = dist.pop(u, None)
                if val is None: continue
                if u in terms:
                    val_sum += (weights[(i, u)] / Q) * val
                for e, v in adj.get(u, ()):
                    cand = val + e_cost[e]
                    if v not in dist or cand > dist[v]:
                        dist[v] = cand
                        bp[v] = (u, e)
            mass = {u: weights[(i, u)] / Q for u in terms}
            for u in reversed(order):
                mu = mass.get(u, 0.0)
                if mu and u in bp:
                    pu, e = bp[u]
                    flow[e] += mu
                    mass[pu] = mass.get(pu, 0.0) + mu
        else:
            layers = {origin: {0: (0.0, None)}}
            bp = {}
            scores = {}
            for u in order:
                layer = layers.pop(u, None)
                if not layer: continue
                for bits, (val, parent) in layer.items():
                    if parent is not None:
                        bp[(u, bits)] = parent
                    if u in terms:
                        key = (i, u)
                        tot = val + (r_term if bits == 3 else 0.0)
                        if key not in scores or tot > scores[key][0]:
                            scores[key] = (tot, (u, bits))
                    for e, v in adj.get(u, ()):
                        nb = bits | (1 if e == a else 0) | (2 if e == b else 0)
                        cand = val + e_cost[e]
                        nl = layers.setdefault(v, {})
                        old = nl.get(nb)
                        if old is None or cand > old[0]:
                            nl[nb] = (cand, (u, bits, e))
            for u in terms:
                w_od = weights[(i, u)] / Q
                tot, node = scores[(i, u)]
                val_sum += w_od * tot
                cur = node
                while cur in bp:
                    pu, pm, e = bp[cur]
                    flow[e] += w_od
                    cur = (pu, pm)

    return float(np.dot(b_full, lam)) + val_sum, b_full - flow


def certify_od_link_dual(g, x_int, weights, Q, a, b, lam_max_int, lam_min_int, scale, threshold):
    """Exact Python-int full-DAG certification of (lam_max_int, lam_min_int) under OD_LINK."""
    sc_max, dp_max = exact_od_link_dp(g, a, b, 1, lam_max_int, scale)
    sc_min, dp_min = exact_od_link_dp(g, a, b, -1, lam_min_int, scale)
    require(sc_max.keys() == weights.keys() and sc_min.keys() == weights.keys(), 'OD mismatch in OD_LINK cert')
    pos_links = np.flatnonzero(x_int > 0)
    num_max = sum(int(x_int[e]) * int(lam_max_int[e]) for e in pos_links) + sum(int(weights[ij]) * int(sc_max[ij]) for ij in weights)
    num_min = sum(int(x_int[e]) * int(lam_min_int[e]) for e in pos_links) + sum(int(weights[ij]) * int(sc_min[ij]) for ij in weights)
    raw = Fraction(100 * (num_max + num_min), int(scale) * int(Q))
    require(raw >= 0, 'negative certified OD_LINK dual bound')
    upper = min(Fraction(100), raw)
    status = 'exact_zero' if upper == 0 else ('certified_below_threshold' if upper < threshold else 'not_resolved_at_threshold')
    return dict(
        upper=rat(upper),
        unclipped_upper=rat(raw),
        max_num=str(num_max),
        min_num=str(num_min),
        max_bound_pp=rat(Fraction(100 * num_max, int(scale) * int(Q))),
        min_neg_bound_pp=rat(Fraction(100 * num_min, int(scale) * int(Q))),
        conclusion=status,
        dp_max=dp_max,
        dp_min=dp_min,
    )


def run_od_link_bundle_7c1(g, x_int, c_price, weights, Q, a, b, m_fre, m7c0, threshold, max_iters=60, bundle_cap=40):
    """7C-1: LP-free Proximal Bundle optimizing full link duals under OD_LINK,
    warm-started from the better of 7C-0 price dual or Frechet dual."""
    st = time.monotonic()
    pos_links = np.flatnonzero(x_int > 0)
    b_full = x_int.astype(float) / Q
    prev_cap = min(unrat(m_fre['upper']), unrat(m7c0['upper']))

    if prev_cap <= Fraction(1, 10**7):
        if unrat(m7c0['upper']) <= unrat(m_fre['upper']):
            lam_max_int = [int(round((m7c0['k_max'] / D) * c_price[e] * CERT_SCALE)) for e in range(g.n.m)]
            lam_min_int = [int(round((m7c0['k_min'] / D) * c_price[e] * CERT_SCALE)) for e in range(g.n.m)]
        else:
            lam_max_int = [0] * g.n.m
            lam_max_int[a if x_int[a] <= x_int[b] else b] = CERT_SCALE
            lam_min_int = [0] * g.n.m
        res = certify_od_link_dual(g, x_int, weights, Q, a, b, lam_max_int, lam_min_int, CERT_SCALE, threshold)
        used_fb = False
        if unrat(res['upper']) > prev_cap:
            used_fb = True
            res['raw_bundle_upper'] = res['upper']
            best_m = m7c0 if unrat(m7c0['upper']) <= unrat(m_fre['upper']) else m_fre
            res['upper'] = best_m['upper']
            res['unclipped_upper'] = best_m.get('unclipped_upper', best_m['upper'])
            res['conclusion'] = best_m['conclusion']
        res.update(iters_max=0, iters_min=0, serious_max=0, serious_min=0, oracle_dps=0, cert_dps=2,
                   seconds=round(time.monotonic() - st, 4), used_fallback=used_fb, scale=CERT_SCALE)
        art = dict(lam_max_int=lam_max_int, lam_min_int=lam_min_int, scale=CERT_SCALE, used_fallback=used_fb)
        return res, art, (np.array(lam_max_int, dtype=float) / CERT_SCALE, np.array(lam_min_int, dtype=float) / CERT_SCALE)

    best_lams = {}
    stats = {}
    oracle_dps = 0

    for side, sign in (('max', 1), ('min', -1)):
        k0 = m7c0['k_' + side]
        lam_p = np.array([(k0 / D) * c_price[e] for e in range(g.n.m)], dtype=float)
        lam_f = np.zeros(g.n.m, dtype=float)
        if sign == 1:
            lam_f[a if x_int[a] <= x_int[b] else b] = 1.0
        elif int(x_int[a]) + int(x_int[b]) > Q:
            lam_f[a] = -1.0; lam_f[b] = -1.0

        fp, gp = eval_od_link_oracle(g, a, b, sign, lam_p, weights, b_full, Q)
        ff, gf = eval_od_link_oracle(g, a, b, sign, lam_f, weights, b_full, Q)
        oracle_dps += 2
        if fp <= ff:
            lam_hat, f_hat, g_hat = lam_p, fp, gp
        else:
            lam_hat, f_hat, g_hat = lam_f, ff, gf

        bundle = [(f_hat, lam_hat[pos_links].copy(), g_hat[pos_links].copy())]
        best_f, best_lam = f_hat, lam_hat.copy()
        gn2 = float(np.dot(g_hat[pos_links], g_hat[pos_links]))
        mu = max(1.0, gn2 / max(1e-7, abs(f_hat) + 1e-5))
        ser = 0
        it_done = 0

        for it in range(max_iters):
            it_done = it + 1
            G = np.array([bg for _, _, bg in bundle], dtype=float)
            e_err = np.array([max(0.0, f_hat - (bf + float(np.dot(bg, lam_hat[pos_links] - bl))))
                              for bf, bl, bg in bundle], dtype=float)
            d_pos, pchg = solve_prox_qp(G, e_err, mu)
            pdec = -pchg
            if pdec * 100.0 < 1e-8:
                break
            lam_try = lam_hat.copy()
            lam_try[pos_links] += d_pos
            f_try, g_try = eval_od_link_oracle(g, a, b, sign, lam_try, weights, b_full, Q)
            oracle_dps += 1
            if f_try < best_f:
                best_f, best_lam = f_try, lam_try.copy()
            dec = f_hat - f_try
            if dec >= 0.1 * pdec and dec > 0.0:
                lam_hat, f_hat = lam_try, f_try
                ser += 1
                if dec >= 0.5 * pdec:
                    mu = max(1e-4, mu * 0.6)
            else:
                mu = min(1e7, mu * 2.0)
            bundle.append((f_try, lam_try[pos_links].copy(), g_try[pos_links].copy()))
            if len(bundle) > bundle_cap:
                bundle.pop(1)

        best_lams[side] = best_lam
        stats[side] = (it_done, ser)

    lam_max_int = [int(round(v * CERT_SCALE)) for v in best_lams['max']]
    lam_min_int = [int(round(v * CERT_SCALE)) for v in best_lams['min']]
    res = certify_od_link_dual(g, x_int, weights, Q, a, b, lam_max_int, lam_min_int, CERT_SCALE, threshold)

    used_fb = False
    if unrat(res['upper']) > prev_cap:
        used_fb = True
        res['raw_bundle_upper'] = res['upper']
        best_m = m7c0 if unrat(m7c0['upper']) <= unrat(m_fre['upper']) else m_fre
        res['upper'] = best_m['upper']
        res['unclipped_upper'] = best_m.get('unclipped_upper', best_m['upper'])
        res['conclusion'] = best_m['conclusion']

    res.update(
        iters_max=stats['max'][0], iters_min=stats['min'][0],
        serious_max=stats['max'][1], serious_min=stats['min'][1],
        oracle_dps=oracle_dps, cert_dps=2, seconds=round(time.monotonic() - st, 4),
        used_fallback=used_fb, scale=CERT_SCALE,
    )
    art = dict(lam_max_int=lam_max_int, lam_min_int=lam_min_int, scale=CERT_SCALE, used_fallback=used_fb)
    return res, art, (best_lams['max'], best_lams['min'])


def run_exact_lp_od_link(n, snap, a, b, lp_time=60.0):
    """Exact full-DAG OD_LINK ground truth via compact 2-state multi-commodity PairLP."""
    st = time.monotonic()
    q_int, x_int, oo, ee, dist, w_int = snap['q'], snap['x'], snap['oo'], snap['ee'], snap['d'], snap['w']
    Q_f = float(int(q_int.sum()) / UNIT)
    n.qoff = q_int.astype(float) / UNIT
    n.demand = Q_f
    obs_q = DAGObservation(n, x_int / UNIT, oo, ee, dist, base_flow=w_int / UNIT)
    plp = PairLP(obs_q, a, b)
    f_min, info_min = plp.optimize(1.0, time_limit=lp_time, max_gap=1e-3)
    f_max, info_max = plp.optimize(-1.0, time_limit=lp_time, max_gap=1e-3)
    elapsed = round(time.monotonic() - st, 4)

    if f_min is None or f_max is None:
        return dict(
            status='lp_unresolved_or_timeout',
            lo_pp=None, hi_pp=None, width_pp=None, outer_width_pp=None,
            primal_dual_gap_pp=None, vars=int(plp.A.shape[1]), rows=int(plp.A.shape[0]),
            min_status=info_min.get('status'), max_status=info_max.get('status'),
            seconds=elapsed,
        )
    lo_pt = 100.0 * float(info_min['coexposure_point']) / Q_f
    hi_pt = 100.0 * float(info_max['coexposure_point']) / Q_f
    lo_dual = 100.0 * float(info_min['objective_bound_volume']) / Q_f
    hi_dual = 100.0 * float(info_max['objective_bound_volume']) / Q_f
    width_pt = max(0.0, hi_pt - lo_pt)
    width_outer = max(width_pt, hi_dual - lo_dual)
    pd_gap = max(0.0, width_outer - width_pt)
    return dict(
        status='optimal',
        lo_pp=lo_pt, hi_pp=hi_pt, width_pp=width_pt, outer_width_pp=width_outer,
        primal_dual_gap_pp=pd_gap, vars=int(plp.A.shape[1]), rows=int(plp.A.shape[0]),
        seconds=elapsed,
    )


def exact_anon_turn_dp(g, anon_turns_set, a, b, sign, lam_int, tau_int_dict, scale):
    """Exact Python-int full-DAG Line-Graph DP under fixed ANON_TURN:
      score_od = max_{p in P_od, turns(p) in anon_turns_set}
                 [sign*scale*r(p) - sum_{e in p} lam_int[e] - sum_{(e1,e2) in p} tau_int[(e1,e2)]]
    Zero-count anonymous turns are strictly forbidden (f_p >= 0, t[e1,e2]=0 => f_p=0)."""
    e_cost = [-int(v) for v in lam_int]
    r_term = int(sign) * int(scale)
    scores = {}
    states = transitions = 0
    for i, origin, terms, order, adj, _ in g.groups['full']:
        has_a = has_b = False
        for lst in adj.values():
            for e, _ in lst:
                if e == a: has_a = True
                elif e == b: has_b = True
        can_co = has_a and has_b

        if not can_co:
            layers = {origin: {-1: 0}}
            for u in order:
                layer = layers.pop(u, None)
                if not layer:
                    continue
                states += len(layer)
                if u in terms:
                    scores[(i, u)] = max(layer.values())
                for e, v in adj.get(u, ()):
                    ec = e_cost[e]
                    best_v = None
                    for pe, val in layer.items():
                        if pe >= 0 and (pe, e) not in anon_turns_set:
                            continue
                        transitions += 1
                        tc = -int(tau_int_dict.get((pe, e), 0)) if pe >= 0 else 0
                        cand = val + ec + tc
                        if best_v is None or cand > best_v:
                            best_v = cand
                    if best_v is not None:
                        nl = layers.setdefault(v, {})
                        if e not in nl or best_v > nl[e]:
                            nl[e] = best_v
            require(not layers, 'incomplete single-bit line-graph exact DP')
        else:
            layers = {origin: {(-1, 0): 0}}
            for u in order:
                layer = layers.pop(u, None)
                if not layer:
                    continue
                states += len(layer)
                if u in terms:
                    key = (i, u)
                    for (_, bits), val in layer.items():
                        tot = val + (r_term if bits == 3 else 0)
                        if key not in scores or tot > scores[key]:
                            scores[key] = tot
                for e, v in adj.get(u, ()):
                    ec = e_cost[e]
                    ebit = (1 if e == a else 0) | (2 if e == b else 0)
                    best_by_bit = {}
                    for (pe, bits), val in layer.items():
                        if pe >= 0 and (pe, e) not in anon_turns_set:
                            continue
                        transitions += 1
                        tc = -int(tau_int_dict.get((pe, e), 0)) if pe >= 0 else 0
                        nb = bits | ebit
                        cand = val + ec + tc
                        if nb not in best_by_bit or cand > best_by_bit[nb]:
                            best_by_bit[nb] = cand
                    if best_by_bit:
                        nl = layers.setdefault(v, {})
                        for nb, val in best_by_bit.items():
                            k2 = (e, nb)
                            if k2 not in nl or val > nl[k2]:
                                nl[k2] = val
            require(not layers, 'incomplete 2-bit line-graph exact DP')
    return scores, dict(states=states, transitions=transitions)


def eval_anon_turn_oracle(g, anon_turns_set, turn_idx, a, b, sign, lam, tau_vec, weights, b_full, t_full, Q):
    """Float subgradient oracle on the pruned ANON_TURN line graph."""
    m = g.n.m
    nT = len(t_full)
    e_cost = [-float(lam[e]) for e in range(m)]
    flow_e = np.zeros(m, dtype=float)
    flow_t = np.zeros(nT, dtype=float)
    val_sum = 0.0
    r_term = float(sign)

    for i, origin, terms, order, adj, _ in g.groups['full']:
        has_a = has_b = False
        for lst in adj.values():
            for e, _ in lst:
                if e == a: has_a = True
                elif e == b: has_b = True
        can_co = has_a and has_b

        if not can_co:
            layers = {origin: {-1: (0.0, None)}}
            bp = {}
            best_term = {}
            for u in order:
                layer = layers.pop(u, None)
                if not layer: continue
                for pe, (val, parent) in layer.items():
                    if parent is not None:
                        bp[(u, pe)] = parent
                    if u in terms:
                        key = (i, u)
                        if key not in best_term or val > best_term[key][0]:
                            best_term[key] = (val, (u, pe))
                for e, v in adj.get(u, ()):
                    ec = e_cost[e]
                    best_v = None
                    best_par = None
                    for pe, (val, _) in layer.items():
                        if pe >= 0 and (pe, e) not in anon_turns_set:
                            continue
                        tc = -float(tau_vec[turn_idx[(pe, e)]]) if pe >= 0 else 0.0
                        cand = val + ec + tc
                        if best_v is None or cand > best_v:
                            best_v = cand
                            best_par = (u, pe, e)
                    if best_v is not None:
                        nl = layers.setdefault(v, {})
                        old = nl.get(e)
                        if old is None or best_v > old[0]:
                            nl[e] = (best_v, best_par)
            for u in terms:
                w_od = weights[(i, u)] / Q
                tot, node = best_term[(i, u)]
                val_sum += w_od * tot
                cur = node
                while cur in bp:
                    pu, ppe, e = bp[cur]
                    flow_e[e] += w_od
                    if ppe >= 0:
                        flow_t[turn_idx[(ppe, e)]] += w_od
                    cur = (pu, ppe)
        else:
            layers = {origin: {(-1, 0): (0.0, None)}}
            bp = {}
            best_term = {}
            for u in order:
                layer = layers.pop(u, None)
                if not layer: continue
                for (pe, bits), (val, parent) in layer.items():
                    if parent is not None:
                        bp[(u, pe, bits)] = parent
                    if u in terms:
                        key = (i, u)
                        tot = val + (r_term if bits == 3 else 0.0)
                        if key not in best_term or tot > best_term[key][0]:
                            best_term[key] = (tot, (u, pe, bits))
                for e, v in adj.get(u, ()):
                    ec = e_cost[e]
                    ebit = (1 if e == a else 0) | (2 if e == b else 0)
                    best_by_bit = {}
                    for (pe, bits), (val, _) in layer.items():
                        if pe >= 0 and (pe, e) not in anon_turns_set:
                            continue
                        tc = -float(tau_vec[turn_idx[(pe, e)]]) if pe >= 0 else 0.0
                        nb = bits | ebit
                        cand = val + ec + tc
                        old = best_by_bit.get(nb)
                        if old is None or cand > old[0]:
                            best_by_bit[nb] = (cand, (u, pe, bits, e))
                    if best_by_bit:
                        nl = layers.setdefault(v, {})
                        for nb, pair_vp in best_by_bit.items():
                            k2 = (e, nb)
                            old = nl.get(k2)
                            if old is None or pair_vp[0] > old[0]:
                                nl[k2] = pair_vp
            for u in terms:
                w_od = weights[(i, u)] / Q
                tot, node = best_term[(i, u)]
                val_sum += w_od * tot
                cur = node
                while cur in bp:
                    pu, ppe, pbits, e = bp[cur]
                    flow_e[e] += w_od
                    if ppe >= 0:
                        flow_t[turn_idx[(ppe, e)]] += w_od
                    cur = (pu, ppe, pbits)

    f_val = float(np.dot(b_full, lam)) + float(np.dot(t_full, tau_vec)) + val_sum
    return f_val, b_full - flow_e, t_full - flow_t


def certify_anon_turn_dual(g, x_int, anon_turns, weights, Q, a, b, lam_max_int, lam_min_int, tau_max_dict, tau_min_dict, scale, threshold):
    """Exact Python-int full-DAG line-graph certification under fixed ANON_TURN."""
    anon_set = set(anon_turns.keys())
    for td in (tau_max_dict, tau_min_dict):
        for (e1, e2) in td:
            require((e1, e2) in anon_set and g.n.v[e1] == g.n.u[e2], 'illegal anonymous turn dual key')
    sc_max, dp_max = exact_anon_turn_dp(g, anon_set, a, b, 1, lam_max_int, tau_max_dict, scale)
    sc_min, dp_min = exact_anon_turn_dp(g, anon_set, a, b, -1, lam_min_int, tau_min_dict, scale)
    require(sc_max.keys() == weights.keys() and sc_min.keys() == weights.keys(), 'OD mismatch in ANON_TURN cert')
    pos_links = np.flatnonzero(x_int > 0)
    num_max = (sum(int(x_int[e]) * int(lam_max_int[e]) for e in pos_links)
               + sum(int(anon_turns[t]) * int(v) for t, v in tau_max_dict.items())
               + sum(int(weights[ij]) * int(sc_max[ij]) for ij in weights))
    num_min = (sum(int(x_int[e]) * int(lam_min_int[e]) for e in pos_links)
               + sum(int(anon_turns[t]) * int(v) for t, v in tau_min_dict.items())
               + sum(int(weights[ij]) * int(sc_min[ij]) for ij in weights))
    raw = Fraction(100 * (num_max + num_min), int(scale) * int(Q))
    require(raw >= 0, 'negative certified ANON_TURN dual bound')
    upper = min(Fraction(100), raw)
    status = 'exact_zero' if upper == 0 else ('certified_below_threshold' if upper < threshold else 'not_resolved_at_threshold')
    return dict(
        upper=rat(upper),
        unclipped_upper=rat(raw),
        max_num=str(num_max),
        min_num=str(num_min),
        conclusion=status,
        dp_max=dp_max,
        dp_min=dp_min,
    )


def run_anon_turn_bundle_8(g, x_int, anon_turns, weights, Q, a, b, m7c1, warm_lams, threshold, max_iters=60, bundle_cap=40):
    """8-Turn: LP-free Proximal Bundle optimizing link + anonymous turn duals (lambda, tau)
    on the pruned line graph, warm-started from 7C-1 incumbent."""
    st = time.monotonic()
    pos_links = np.flatnonzero(x_int > 0)
    nL = len(pos_links)
    turn_keys = sorted(anon_turns.keys())
    turn_idx = {t: idx for idx, t in enumerate(turn_keys)}
    anon_set = set(turn_keys)
    b_full = x_int.astype(float) / Q
    t_full = np.array([anon_turns[t] / Q for t in turn_keys], dtype=float)
    prev_cap = unrat(m7c1['upper'])

    if prev_cap <= Fraction(1, 10**7) or max_iters <= 0:
        lam_max_int = [int(round(v * CERT_SCALE)) for v in warm_lams[0]]
        lam_min_int = [int(round(v * CERT_SCALE)) for v in warm_lams[1]]
        res = certify_anon_turn_dual(g, x_int, anon_turns, weights, Q, a, b, lam_max_int, lam_min_int, {}, {}, CERT_SCALE, threshold)
        used_fb = False
        if unrat(res['upper']) > prev_cap:
            used_fb = True
            res['raw_bundle_upper'] = res['upper']
            res['upper'] = m7c1['upper']
            res['unclipped_upper'] = m7c1['unclipped_upper']
            res['conclusion'] = m7c1['conclusion']
        res.update(iters_max=0, iters_min=0, serious_max=0, serious_min=0, oracle_dps=0, cert_dps=2,
                   nonzero_turns_max=0, nonzero_turns_min=0,
                   seconds=round(time.monotonic() - st, 4), used_fallback=used_fb, scale=CERT_SCALE)
        art = dict(lam_max_int=lam_max_int, lam_min_int=lam_min_int,
                   tau_max=[], tau_min=[], scale=CERT_SCALE, used_fallback=used_fb)
        return res, art

    best_lams = {}
    best_taus = {}
    stats = {}
    oracle_dps = 0

    for side, sign, w_lam in (('max', 1, warm_lams[0]), ('min', -1, warm_lams[1])):
        lam_hat = w_lam.copy()
        tau_hat = np.zeros(len(turn_keys), dtype=float)
        f_hat, g_lam, g_tau = eval_anon_turn_oracle(g, anon_set, turn_idx, a, b, sign, lam_hat, tau_hat, weights, b_full, t_full, Q)
        oracle_dps += 1
        v_hat = np.concatenate([lam_hat[pos_links], tau_hat])
        g_hat = np.concatenate([g_lam[pos_links], g_tau])
        bundle = [(f_hat, v_hat.copy(), g_hat.copy())]
        best_f, best_lam, best_tau = f_hat, lam_hat.copy(), tau_hat.copy()
        mu = max(1.0, float(np.dot(g_hat, g_hat)) / max(1e-7, abs(f_hat) + 1e-5))
        ser = 0
        it_done = 0

        for it in range(max_iters):
            it_done = it + 1
            G = np.array([bg for _, _, bg in bundle], dtype=float)
            e_err = np.array([max(0.0, f_hat - (bf + float(np.dot(bg, v_hat - bv))))
                              for bf, bv, bg in bundle], dtype=float)
            dv, pchg = solve_prox_qp(G, e_err, mu)
            pdec = -pchg
            if pdec * 100.0 < 1e-8:
                break
            lam_try = lam_hat.copy(); lam_try[pos_links] += dv[:nL]
            tau_try = tau_hat + dv[nL:]
            f_try, gl_try, gt_try = eval_anon_turn_oracle(g, anon_set, turn_idx, a, b, sign, lam_try, tau_try, weights, b_full, t_full, Q)
            oracle_dps += 1
            v_try = np.concatenate([lam_try[pos_links], tau_try])
            g_try = np.concatenate([gl_try[pos_links], gt_try])
            if f_try < best_f:
                best_f, best_lam, best_tau = f_try, lam_try.copy(), tau_try.copy()
            dec = f_hat - f_try
            if dec >= 0.1 * pdec and dec > 0.0:
                lam_hat, tau_hat, f_hat, v_hat = lam_try, tau_try, f_try, v_try
                ser += 1
                if dec >= 0.5 * pdec:
                    mu = max(1e-4, mu * 0.6)
            else:
                mu = min(1e7, mu * 2.0)
            bundle.append((f_try, v_try.copy(), g_try.copy()))
            if len(bundle) > bundle_cap:
                bundle.pop(1)

        best_lams[side] = best_lam
        best_taus[side] = best_tau
        stats[side] = (it_done, ser)

    lam_max_int = [int(round(v * CERT_SCALE)) for v in best_lams['max']]
    lam_min_int = [int(round(v * CERT_SCALE)) for v in best_lams['min']]
    tau_max_dict = {turn_keys[j]: int(round(v * CERT_SCALE)) for j, v in enumerate(best_taus['max']) if int(round(v * CERT_SCALE)) != 0}
    tau_min_dict = {turn_keys[j]: int(round(v * CERT_SCALE)) for j, v in enumerate(best_taus['min']) if int(round(v * CERT_SCALE)) != 0}

    res = certify_anon_turn_dual(g, x_int, anon_turns, weights, Q, a, b, lam_max_int, lam_min_int, tau_max_dict, tau_min_dict, CERT_SCALE, threshold)
    used_fb = False
    if unrat(res['upper']) > prev_cap:
        used_fb = True
        res['raw_bundle_upper'] = res['upper']
        res['upper'] = m7c1['upper']
        res['unclipped_upper'] = m7c1['unclipped_upper']
        res['conclusion'] = m7c1['conclusion']

    res.update(
        iters_max=stats['max'][0], iters_min=stats['min'][0],
        serious_max=stats['max'][1], serious_min=stats['min'][1],
        oracle_dps=oracle_dps, cert_dps=2,
        nonzero_turns_max=len(tau_max_dict), nonzero_turns_min=len(tau_min_dict),
        seconds=round(time.monotonic() - st, 4), used_fallback=used_fb, scale=CERT_SCALE,
    )
    art = dict(
        lam_max_int=lam_max_int, lam_min_int=lam_min_int,
        tau_max=[[e1, e2, v] for (e1, e2), v in sorted(tau_max_dict.items())],
        tau_min=[[e1, e2, v] for (e1, e2), v in sorted(tau_min_dict.items())],
        scale=CERT_SCALE, used_fallback=used_fb,
    )
    return res, art


def verify_pair_independent(g, x_int, anon_turns, c_price, shortest, S, Q, weights, saved, threshold):
    """Independent exact Python-int replay of all certificate tiers (no optimization, no shortcuts)."""
    a, b = int(saved['a']), int(saved['b'])
    m = saved['methods']
    arts = saved['artifacts']
    dp_checks = 0

    fre_chk = frechet_bound(x_int, Q, a, b, threshold)
    require(fre_chk['upper'] == m['frechet']['upper'], 'Frechet mismatch')

    for tag, mode in (('7a_global_price', 'global'), ('7b_od_price', 'od'), ('7c0_signed_od', 'signed')):
        rec = m[tag]
        tot = Fraction(0)
        for side, sign in (('max', 1), ('min', -1)):
            k = int(rec['k_' + side])
            lam_k = [k * int(ce) for ce in c_price]
            raw_sc, _ = exact_od_link_dp(g, a, b, sign, lam_k, D)
            dp_checks += 1
            require(raw_sc.keys() == weights.keys(), 'verify OD mismatch')
            scores = {ij: raw_sc[ij] + k * int(shortest[ij]) for ij in weights}
            if mode == 'global':
                inter = Fraction(100 * max(0, max(scores.values())), D)
            elif mode == 'od':
                inter = Fraction(100 * sum(weights[ij] * max(0, r) for ij, r in scores.items()), D * int(Q))
            else:
                inter = Fraction(100 * sum(weights[ij] * r for ij, r in scores.items()), D * int(Q))
            tot += inter + Fraction(100 * k * int(S), D * int(Q))
        require(rat(min(Fraction(100), tot)) == rec['upper'], f'{tag} verify mismatch')

    a7 = arts['7c1_link_bundle']
    c7 = certify_od_link_dual(g, x_int, weights, Q, a, b, a7['lam_max_int'], a7['lam_min_int'], a7['scale'], threshold)
    dp_checks += 2
    if a7.get('used_fallback'):
        require(c7['upper'] == m['7c1_link_bundle']['raw_bundle_upper'], '7C-1 fallback mismatch')
    else:
        require(c7['upper'] == m['7c1_link_bundle']['upper'], '7C-1 verify mismatch')

    a8 = arts['8_turn_bundle']
    tm_max = {(int(e1), int(e2)): int(v) for e1, e2, v in a8['tau_max']}
    tm_min = {(int(e1), int(e2)): int(v) for e1, e2, v in a8['tau_min']}
    c8 = certify_anon_turn_dual(g, x_int, anon_turns, weights, Q, a, b, a8['lam_max_int'], a8['lam_min_int'], tm_max, tm_min, a8['scale'], threshold)
    dp_checks += 2
    if a8.get('used_fallback'):
        require(c8['upper'] == m['8_turn_bundle']['raw_bundle_upper'], '8-Turn fallback mismatch')
    else:
        require(c8['upper'] == m['8_turn_bundle']['upper'], '8-Turn verify mismatch')

    u_fre = unrat(m['frechet']['upper'])
    u_7a = unrat(m['7a_global_price']['upper'])
    u_7b = unrat(m['7b_od_price']['upper'])
    u_7c0 = unrat(m['7c0_signed_od']['upper'])
    u_7c1 = unrat(m['7c1_link_bundle']['upper'])
    u_8t = unrat(m['8_turn_bundle']['upper'])
    require(u_7c0 <= u_7b <= u_7a, 'price tier dominance failed')
    require(u_8t <= u_7c1 <= min(u_fre, u_7c0), 'bundle dominance failed')
    lp_rec = saved.get('exact_lp_od_link', {})
    if lp_rec.get('status') == 'optimal':
        require(float(u_7c1) + 1e-5 >= float(lp_rec['width_pp']), f'7C-1 {float(u_7c1)} < exact LP {lp_rec["width_pp"]}')
    return dp_checks
