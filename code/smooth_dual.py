"""Step 1 Dual Solvers:
  1. Kiwiel-fixed Proximal Bundle (fixes null-step mu explosion, aggregate cut retention, combined warm-start)
  2. Smooth Entropic (LogSumExp) Full-DAG / Product-DAG Dual + L-BFGS-B Homotopy
Both solvers are strictly certified via exact Python-int full-DAG DP at CERT_SCALE = 10^9.
"""
import math, time
from fractions import Fraction
import numpy as np
from scipy.optimize import minimize
from implicit_dag import Automaton
from od_certificate import split_terms
from precision import D, rat, unrat
from stage8_core import solve_prox_qp, eval_od_link_oracle, certify_od_link_dual, CERT_SCALE
from dual_bundle import MultiAutomaton, eval_side_oracle, certify_pair_dual


def _kiwiel_bundle_loop(eval_fn, v_init, f_init, g_init, den, max_iters=60, bundle_cap=40):
    """Standard stabilized proximal bundle:
    - Does NOT double mu on every null step (only gently adapts after 6 consecutive null steps).
    - Retains the aggregate cut when pruning bundle capacity.
    """
    v_hat = v_init.copy()
    f_hat = float(f_init)
    g_hat = g_init.copy()
    bundle = [(f_hat, v_hat.copy(), g_hat.copy())]
    best_f = f_hat
    best_v = v_hat.copy()

    gn2 = float(np.dot(g_hat, g_hat))
    mu = max(1.0, min(1e3, gn2 / max(1e-6, abs(f_hat) + 1e-4)))
    serious = 0
    null_streak = 0
    it_done = 0
    evals = 0

    for it in range(max_iters):
        it_done = it + 1
        G = np.array([bg for _, _, bg in bundle], dtype=float)
        e_err = np.array([max(0.0, f_hat - (bf + float(np.dot(bg, v_hat - bv))))
                          for bf, bv, bg in bundle], dtype=float)
        d, pchg = solve_prox_qp(G, e_err, mu)
        pdec = -pchg
        if pdec * 100.0 / den < 1e-9:
            break
        v_try = v_hat + d
        f_try, g_try = eval_fn(v_try)
        evals += 1
        if f_try < best_f:
            best_f = f_try
            best_v = v_try.copy()
        v_old = v_hat.copy()
        f_old = f_hat
        mu_old = mu
        g_agg = -mu_old * d
        e_agg_old = max(0.0, pdec - float(np.dot(g_agg, g_agg)) / mu_old)
        f_agg_old = f_old - e_agg_old

        dec = f_hat - f_try
        if dec >= 0.1 * pdec and dec > 0.0:
            v_hat, f_hat = v_try, f_try
            serious += 1
            null_streak = 0
            if dec >= 0.5 * pdec:
                mu = max(1e-2, mu * 0.7)
        else:
            null_streak += 1
            if null_streak >= 6:
                mu = min(1e4, mu * 1.5)
                null_streak = 0
        bundle.append((f_try, v_try.copy(), g_try.copy()))
        if len(bundle) > bundle_cap:
            bundle = [bundle[0], (f_agg_old, v_old, g_agg.copy())] + bundle[-(bundle_cap - 2):]
    return best_v, best_f, it_done, serious, evals


def run_fixed_bundle_od_link(g, x_int, c_price, weights, Q, a, b, m_fre, m7c0, threshold, max_iters=60, r_ref=None):
    """Kiwiel-fixed proximal bundle on OD_LINK with combined (Frechet + price) warm-start."""
    st = time.monotonic()
    pos_links = np.flatnonzero(x_int > 0)
    b_full = x_int.astype(float) / Q
    prev_cap = min(unrat(m_fre['upper']), unrat(m7c0['upper']))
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
        lam_c = lam_f + (10240.0 / D) * np.array(c_price, dtype=float)

        cands = []
        for l0 in (lam_p, lam_f, lam_c):
            fv, gv = eval_od_link_oracle(g, a, b, sign, l0, weights, b_full, Q)
            oracle_dps += 1
            cands.append((fv, l0, gv))
        f0, lam0, g0 = min(cands, key=lambda t: t[0])

        if prev_cap <= Fraction(1, 10**7):
            best_lams[side] = lam0
            stats[side] = (0, 0)
            continue

        def eval_fn(v_pos):
            lf = np.zeros(g.n.m, dtype=float)
            lf[pos_links] = v_pos
            fv, gv = eval_od_link_oracle(g, a, b, sign, lf, weights, b_full, Q)
            return fv, gv[pos_links]

        v_best, _, it_d, ser, evs = _kiwiel_bundle_loop(eval_fn, lam0[pos_links], f0, g0[pos_links], 1, max_iters=max_iters)
        oracle_dps += evs
        lf = np.zeros(g.n.m, dtype=float)
        lf[pos_links] = v_best
        best_lams[side] = lf
        stats[side] = (it_d, ser)

    lam_max_int = [int(round(v * CERT_SCALE)) for v in best_lams['max']]
    lam_min_int = [int(round(v * CERT_SCALE)) for v in best_lams['min']]
    res = certify_od_link_dual(g, x_int, weights, Q, a, b, lam_max_int, lam_min_int, CERT_SCALE, threshold)
    used_fb = False
    sc_out = CERT_SCALE
    if unrat(res['upper']) > prev_cap:
        used_fb = True
        res['raw_upper'] = res['upper']
        if unrat(m7c0['upper']) <= unrat(m_fre['upper']):
            lam_max_int = [int(m7c0['k_max']) * int(ce) for ce in c_price]
            lam_min_int = [int(m7c0['k_min']) * int(ce) for ce in c_price]
            sc_out = D
        else:
            lam_max_int = [0] * g.n.m; lam_min_int = [0] * g.n.m
            lam_max_int[a if x_int[a] <= x_int[b] else b] = CERT_SCALE
            if int(x_int[a]) + int(x_int[b]) > Q:
                lam_min_int[a] = -CERT_SCALE; lam_min_int[b] = -CERT_SCALE
            sc_out = CERT_SCALE
        fb_cert = certify_od_link_dual(g, x_int, weights, Q, a, b, lam_max_int, lam_min_int, sc_out, threshold)
        res['upper'] = fb_cert['upper']
        res['unclipped_upper'] = fb_cert['unclipped_upper']
        res['conclusion'] = fb_cert['conclusion']
    res.update(iters_max=stats['max'][0], iters_min=stats['min'][0],
               serious_max=stats['max'][1], serious_min=stats['min'][1],
               oracle_dps=oracle_dps, cert_dps=2, seconds=round(time.monotonic() - st, 4),
               used_fallback=used_fb, scale=sc_out)
    art = dict(lam_max_int=lam_max_int, lam_min_int=lam_min_int, scale=sc_out, used_fallback=used_fb)
    return res, art


def run_fixed_bundle_windowed(g, x_int, c_price, weights, Q, record, m7c0, threshold, max_iters=60):
    """Kiwiel-fixed proximal bundle on windowed Product-DAG (Suite B)."""
    st = time.monotonic()
    cert = record['certificate']
    a, b, den = record['a'], record['b'], int(cert['den'])
    edge_c, _, pat_pairs = split_terms(cert)
    patterns = [p for p, _ in pat_pairs]
    w0 = np.array([float(v) for _, v in pat_pairs], dtype=float)
    w_int = [int(v) * CERT_SCALE for _, v in pat_pairs]
    pos_links = np.flatnonzero(x_int > 0)
    b_full = x_int.astype(float) / Q

    if unrat(m7c0['upper']) == 0:
        lp_int = [int(round(((m7c0['k_pos'] / D) * c_price[e] - edge_c.get(e, 0)) * CERT_SCALE)) for e in range(g.n.m)]
        ln_int = [int(round(((m7c0['k_neg'] / D) * c_price[e] + edge_c.get(e, 0)) * CERT_SCALE)) for e in range(g.n.m)]
        res = certify_pair_dual(g, x_int, weights, Q, a, b, den, patterns, w_int, lp_int, ln_int, CERT_SCALE, threshold)
        res.update(iters_pos=0, iters_neg=0, serious_pos=0, serious_neg=0,
                   oracle_dps=0, cert_dps=2, seconds=round(time.monotonic() - st, 4),
                   used_fallback=False, scale=CERT_SCALE)
        return res, dict(patterns=[list(p) for p in patterns], w_int=w_int,
                         lam_pos_int=lp_int, lam_neg_int=ln_int, scale=CERT_SCALE, used_fallback=False)

    mac = MultiAutomaton(patterns)
    best_lams = {}
    stats = {}
    oracle_dps = 0
    for side, sign in (('pos', 1), ('neg', -1)):
        k0 = m7c0['k_' + side]
        lam0 = np.array([(k0 / D) * c_price[e] - sign * edge_c.get(e, 0) for e in range(g.n.m)], dtype=float)
        f0, g0, _ = eval_side_oracle(g, a, b, den, mac, w0, sign, lam0, weights, b_full, Q)
        oracle_dps += 1

        def eval_fn(v_pos):
            lf = np.zeros(g.n.m, dtype=float)
            lf[pos_links] = v_pos
            fv, gv, _ = eval_side_oracle(g, a, b, den, mac, w0, sign, lf, weights, b_full, Q)
            return fv, gv[pos_links]

        v_best, _, it_d, ser, evs = _kiwiel_bundle_loop(eval_fn, lam0[pos_links], f0, g0[pos_links], den, max_iters=max_iters)
        oracle_dps += evs
        lf = np.zeros(g.n.m, dtype=float)
        lf[pos_links] = v_best
        best_lams[side] = lf
        stats[side] = (it_d, ser)

    lp_int = [int(round(v * CERT_SCALE)) for v in best_lams['pos']]
    ln_int = [int(round(v * CERT_SCALE)) for v in best_lams['neg']]
    res = certify_pair_dual(g, x_int, weights, Q, a, b, den, patterns, w_int, lp_int, ln_int, CERT_SCALE, threshold)
    used_fb = False
    if unrat(res['upper']) > unrat(m7c0['upper']):
        used_fb = True
        res['raw_upper'] = res['upper']
        res['upper'] = m7c0['upper']
        res['unclipped_upper'] = m7c0['unclipped_upper']
        res['conclusion'] = m7c0['conclusion']
    res.update(iters_pos=stats['pos'][0], iters_neg=stats['neg'][0],
               serious_pos=stats['pos'][1], serious_neg=stats['neg'][1],
               oracle_dps=oracle_dps, cert_dps=2, seconds=round(time.monotonic() - st, 4),
               used_fallback=used_fb, scale=CERT_SCALE)
    art = dict(patterns=[list(p) for p in patterns], w_int=w_int,
               lam_pos_int=lp_int, lam_neg_int=ln_int, scale=CERT_SCALE, used_fallback=used_fb)
    return res, art


def compile_od_link_dag(g, a, b, weights, Q):
    """Compile compact per-origin topological DAGs for fast forward-backward LSE DP."""
    compiled = []
    for i, origin, terms, order, adj, _ in g.groups['full']:
        reach = {origin}
        for u in order:
            if u in reach:
                for _, v in adj.get(u, ()):
                    reach.add(v)
        nodes = [u for u in order if u in reach]
        nmap = {u: idx for idx, u in enumerate(nodes)}
        V = len(nodes)
        out_arcs = [[] for _ in range(V)]
        has_a = has_b = False
        for u in nodes:
            ui = nmap[u]
            for e, v in adj.get(u, ()):
                if v in nmap:
                    out_arcs[ui].append((nmap[v], e))
                    if e == a: has_a = True
                    elif e == b: has_b = True
        term_idx = [nmap[u] for u in terms if u in nmap]
        term_w = [weights[(i, u)] / Q for u in terms if u in nmap]
        compiled.append((V, nmap[origin], out_arcs, term_idx, term_w, has_a and has_b))
    return compiled


def smooth_od_link_val_grad(comp, a, b, sign, lam, b_full, tau):
    """Exact C^inf LogSumExp dual objective F_tau(lam) and exact gradient nabla F_tau(lam)."""
    inv_tau = 1.0 / tau
    e_w = -lam * inv_tau
    r_w = sign * inv_tau
    flow = np.zeros(len(b_full), dtype=float)
    val_sum = 0.0
    NEG_INF = -1e300
    exp = math.exp; log = math.log; log1p = math.log1p

    for V, o_idx, out_arcs, term_idx, term_w, can_co in comp:
        if not can_co:
            alpha = [NEG_INF] * V
            alpha[o_idx] = 0.0
            for u in range(V):
                au = alpha[u]
                if au <= -1e290: continue
                for v, e in out_arcs[u]:
                    cand = au + e_w[e]
                    av = alpha[v]
                    if av <= -1e290: alpha[v] = cand
                    elif cand >= av:
                        diff = av - cand
                        alpha[v] = cand + log1p(exp(diff)) if diff > -700.0 else cand
                    else:
                        diff = cand - av
                        alpha[v] = av + log1p(exp(diff)) if diff > -700.0 else av
            adj = [0.0] * V
            for ti, tw in zip(term_idx, term_w):
                val_sum += tw * tau * alpha[ti]
                adj[ti] += tw
            for u in range(V - 1, -1, -1):
                au = alpha[u]
                if au <= -1e290: continue
                acc = 0.0
                for v, e in out_arcs[u]:
                    adv = adj[v]
                    if adv == 0.0: continue
                    diff = au + e_w[e] - alpha[v]
                    if diff > -700.0:
                        f_uv = adv * exp(diff)
                        flow[e] += f_uv
                        acc += f_uv
                adj[u] += acc
        else:
            alpha = [NEG_INF] * (4 * V)
            alpha[4 * o_idx] = 0.0
            for u in range(V):
                base_u = 4 * u
                for bits in range(4):
                    au = alpha[base_u + bits]
                    if au <= -1e290: continue
                    for v, e in out_arcs[u]:
                        nb = bits | (1 if e == a else 0) | (2 if e == b else 0)
                        idx_v = 4 * v + nb
                        cand = au + e_w[e]
                        av = alpha[idx_v]
                        if av <= -1e290: alpha[idx_v] = cand
                        elif cand >= av:
                            diff = av - cand
                            alpha[idx_v] = cand + log1p(exp(diff)) if diff > -700.0 else cand
                        else:
                            diff = cand - av
                            alpha[idx_v] = av + log1p(exp(diff)) if diff > -700.0 else av
            adj = [0.0] * (4 * V)
            for ti, tw in zip(term_idx, term_w):
                base_t = 4 * ti
                vals = [alpha[base_t + m] + (r_w if m == 3 else 0.0) for m in range(4)]
                mmax = max(vals)
                exps = [exp(v - mmax) if (v > -1e290 and v - mmax > -700.0) else 0.0 for v in vals]
                Z = sum(exps)
                val_sum += tw * tau * (mmax + log(Z))
                invZ = tw / Z
                for m in range(4):
                    if exps[m] > 0.0:
                        adj[base_t + m] += exps[m] * invZ
            for u in range(V - 1, -1, -1):
                base_u = 4 * u
                for bits in range(4):
                    au = alpha[base_u + bits]
                    if au <= -1e290: continue
                    acc = 0.0
                    for v, e in out_arcs[u]:
                        nb = bits | (1 if e == a else 0) | (2 if e == b else 0)
                        idx_v = 4 * v + nb
                        adv = adj[idx_v]
                        if adv == 0.0: continue
                        diff = au + e_w[e] - alpha[idx_v]
                        if diff > -700.0:
                            f_uv = adv * exp(diff)
                            flow[e] += f_uv
                            acc += f_uv
                    adj[base_u + bits] += acc

    return float(np.dot(b_full, lam)) + val_sum, b_full - flow


def run_smooth_lbfgs_od_link(g, x_int, c_price, weights, Q, a, b, m_fre, m7c0, threshold,
                             schedule=((5e-2, 20), (5e-3, 25), (5e-4, 30), (5e-5, 30), (1e-7, 20)), r_ref=None):
    """Entropic smooth dual L-BFGS-B homotopy on OD_LINK with exact integer DP certification."""
    st = time.monotonic()
    pos_links = np.flatnonzero(x_int > 0)
    b_full = x_int.astype(float) / Q
    prev_cap = min(unrat(m_fre['upper']), unrat(m7c0['upper']))

    comp = compile_od_link_dag(g, a, b, weights, Q)
    best_side_lam = {}
    best_side_int = {}
    nfev_tot = 0

    for side, sign in (('max', 1), ('min', -1)):
        k0 = m7c0['k_' + side]
        lam_p = np.array([(k0 / D) * c_price[e] for e in range(g.n.m)], dtype=float)
        lam_f = np.zeros(g.n.m, dtype=float)
        if sign == 1:
            lam_f[a if x_int[a] <= x_int[b] else b] = 1.0
        elif int(x_int[a]) + int(x_int[b]) > Q:
            lam_f[a] = -1.0; lam_f[b] = -1.0
        lam_c = lam_f + (10240.0 / D) * np.array(c_price, dtype=float)

        cands = []
        for l0 in (lam_p, lam_f, lam_c):
            fv, _ = eval_od_link_oracle(g, a, b, sign, l0, weights, b_full, Q)
            cands.append((fv, l0))
        f0, lam0 = min(cands, key=lambda t: t[0])

        if prev_cap <= Fraction(1, 10**7):
            best_side_lam[side] = lam0
            best_side_int[side] = [int(round(v * CERT_SCALE)) for v in lam0]
            continue

        x_vec = lam0[pos_links].copy()
        inc_lam = lam0.copy()
        inc_val = f0

        for tau, maxit in schedule:
            def obj(xv):
                lf = np.zeros(g.n.m, dtype=float)
                lf[pos_links] = xv
                fv, gv = smooth_od_link_val_grad(comp, a, b, sign, lf, b_full, tau)
                return fv, gv[pos_links]
            opt = minimize(obj, x_vec, method='L-BFGS-B', jac=True,
                           options={'maxiter': maxit, 'ftol': 1e-15, 'gtol': 1e-11})
            nfev_tot += int(opt.nfev)
            x_vec = opt.x
            lf = np.zeros(g.n.m, dtype=float)
            lf[pos_links] = x_vec
            ex_f, _ = eval_od_link_oracle(g, a, b, sign, lf, weights, b_full, Q)
            if ex_f < inc_val:
                inc_val = ex_f
                inc_lam = lf

        best_side_lam[side] = inc_lam
        best_side_int[side] = [int(round(v * CERT_SCALE)) for v in inc_lam]

    res = certify_od_link_dual(g, x_int, weights, Q, a, b, best_side_int['max'], best_side_int['min'], CERT_SCALE, threshold)
    used_fb = False
    if unrat(res['upper']) > prev_cap:
        used_fb = True
        res['raw_upper'] = res['upper']
        best_m = m7c0 if unrat(m7c0['upper']) <= unrat(m_fre['upper']) else m_fre
        res['upper'] = best_m['upper']
        res['unclipped_upper'] = best_m.get('unclipped_upper', best_m['upper'])
        res['conclusion'] = best_m['conclusion']
    res.update(nfev=nfev_tot, cert_dps=2, seconds=round(time.monotonic() - st, 4),
               used_fallback=used_fb, scale=CERT_SCALE)
    art = dict(lam_max_int=best_side_int['max'], lam_min_int=best_side_int['min'],
               scale=CERT_SCALE, used_fallback=used_fb)
    return res, art, (best_side_lam['max'], best_side_lam['min'])


def compile_product_dag(g, cert, a, b, weights, Q):
    """Precompile exact topological product DAG (u, ac_state, target_mask) per origin."""
    edge_c, od_c, pat_pairs = split_terms(cert)
    ac = Automaton(pat_pairs)
    den = int(cert['den'])
    compiled = []
    tot_states = tot_trans = 0
    for i, origin, terms, order, adj, _ in g.groups['full']:
        smap = {}
        nodes_u = []
        out_arcs = []
        term_list = []
        by_u = {origin: {(0, 0)}}
        for u in order:
            st_set = by_u.pop(u, None)
            if not st_set: continue
            for s, mask in sorted(st_set):
                uid = len(nodes_u)
                smap[(u, s, mask)] = uid
                nodes_u.append((u, s, mask))
                out_arcs.append([])
                if u in terms:
                    ht = float(od_c.get((i, u), 0) - den * (mask == 3))
                    term_list.append((uid, weights[(i, u)] / Q, ht, (i, u)))
            for e, v in adj.get(u, ()):
                eb = (1 if e == a else 0) | (2 if e == b else 0)
                nxt_set = by_u.setdefault(v, set())
                for s, mask in st_set:
                    ns, _ = ac.step(s, e)
                    nxt_set.add((ns, mask | eb))
        for uid, (u, s, mask) in enumerate(nodes_u):
            arcs_u = out_arcs[uid]
            for e, v in adj.get(u, ()):
                ns, win = ac.step(s, e)
                nm = mask | (1 if e == a else 0) | (2 if e == b else 0)
                arcs_u.append((smap[(v, ns, nm)], e, float(edge_c.get(e, 0) + win)))
        od_groups = {}
        for uid, w_od, ht, key in term_list:
            od_groups.setdefault(key, (w_od, []))[1].append((uid, ht))
        compiled.append((len(nodes_u), out_arcs, list(od_groups.values())))
        tot_states += len(nodes_u)
        tot_trans += sum(len(a_u) for a_u in out_arcs)
    return compiled, tot_states, tot_trans


def smooth_product_val_grad(compiled, sign, lam, b_full, tau):
    inv_tau = 1.0 / tau
    e_lam = -lam * inv_tau
    s_inv = sign * inv_tau
    flow = np.zeros(len(b_full), dtype=float)
    val_sum = 0.0
    NEG_INF = -1e300
    exp = math.exp; log = math.log; log1p = math.log1p

    for V, out_arcs, od_groups in compiled:
        alpha = [NEG_INF] * V
        alpha[0] = 0.0
        for u in range(V):
            au = alpha[u]
            if au <= -1e290: continue
            for v, e, h_rew in out_arcs[u]:
                cand = au + s_inv * h_rew + e_lam[e]
                av = alpha[v]
                if av <= -1e290: alpha[v] = cand
                elif cand >= av:
                    diff = av - cand
                    alpha[v] = cand + log1p(exp(diff)) if diff > -700.0 else cand
                else:
                    diff = cand - av
                    alpha[v] = av + log1p(exp(diff)) if diff > -700.0 else av
        adj = [0.0] * V
        for w_od, st_list in od_groups:
            if len(st_list) == 1:
                uid, ht = st_list[0]
                val_sum += w_od * (tau * alpha[uid] + sign * ht)
                adj[uid] += w_od
            else:
                vals = [alpha[uid] + s_inv * ht for uid, ht in st_list]
                mmax = max(vals)
                exps = [exp(v - mmax) if (v > -1e290 and v - mmax > -700.0) else 0.0 for v in vals]
                Z = sum(exps)
                val_sum += w_od * tau * (mmax + log(Z))
                invZ = w_od / Z
                for (uid, _), ex in zip(st_list, exps):
                    if ex > 0.0:
                        adj[uid] += ex * invZ
        for u in range(V - 1, -1, -1):
            au = alpha[u]
            if au <= -1e290: continue
            acc = 0.0
            for v, e, h_rew in out_arcs[u]:
                adv = adj[v]
                if adv == 0.0: continue
                diff = au + s_inv * h_rew + e_lam[e] - alpha[v]
                if diff > -700.0:
                    f_uv = adv * exp(diff)
                    flow[e] += f_uv
                    acc += f_uv
            adj[u] += acc

    return float(np.dot(b_full, lam)) + val_sum, b_full - flow


def run_smooth_lbfgs_windowed(g, x_int, c_price, weights, Q, record, m7c0, threshold,
                              schedule=((5e-3, 25), (5e-4, 30), (5e-5, 35), (5e-6, 35))):
    """Entropic smooth dual L-BFGS-B homotopy on Windowed Product-DAG (Suite B)."""
    st = time.monotonic()
    cert = record['certificate']
    a, b, den = record['a'], record['b'], int(cert['den'])
    edge_c, _, pat_pairs = split_terms(cert)
    patterns = [p for p, _ in pat_pairs]
    w_int = [int(v) * CERT_SCALE for _, v in pat_pairs]
    pos_links = np.flatnonzero(x_int > 0)
    b_full = x_int.astype(float) / Q

    if unrat(m7c0['upper']) == 0:
        lp_int = [int(round(((m7c0['k_pos'] / D) * c_price[e] - edge_c.get(e, 0)) * CERT_SCALE)) for e in range(g.n.m)]
        ln_int = [int(round(((m7c0['k_neg'] / D) * c_price[e] + edge_c.get(e, 0)) * CERT_SCALE)) for e in range(g.n.m)]
        res = certify_pair_dual(g, x_int, weights, Q, a, b, den, patterns, w_int, lp_int, ln_int, CERT_SCALE, threshold)
        res.update(nfev=0, cert_dps=2, seconds=round(time.monotonic() - st, 4),
                   used_fallback=False, scale=CERT_SCALE)
        return res, dict(patterns=[list(p) for p in patterns], w_int=w_int,
                         lam_pos_int=lp_int, lam_neg_int=ln_int, scale=CERT_SCALE, used_fallback=False), (
            np.array(lp_int, dtype=float) / CERT_SCALE, np.array(ln_int, dtype=float) / CERT_SCALE
        )

    comp, nst, ntr = compile_product_dag(g, cert, a, b, weights, Q)
    mac = MultiAutomaton(patterns)
    w0 = np.array([float(v) for _, v in pat_pairs], dtype=float)
    best_side_lam = {}
    best_side_int = {}
    nfev_tot = 0

    for side, sign in (('pos', 1), ('neg', -1)):
        k0 = m7c0['k_' + side]
        lam0 = np.array([(k0 / D) * c_price[e] for e in range(g.n.m)], dtype=float)
        x_vec = lam0[pos_links].copy()
        inc_abs = np.array([lam0[e] - sign * edge_c.get(e, 0) for e in range(g.n.m)], dtype=float)
        inc_val, _, _ = eval_side_oracle(g, a, b, den, mac, w0, sign, inc_abs, weights, b_full, Q)

        for tau, maxit in schedule:
            def obj(xv):
                lf = np.zeros(g.n.m, dtype=float)
                lf[pos_links] = xv
                fv, gv = smooth_product_val_grad(comp, sign, lf, b_full, tau)
                return fv, gv[pos_links]
            opt = minimize(obj, x_vec, method='L-BFGS-B', jac=True,
                           options={'maxiter': maxit, 'ftol': 1e-15, 'gtol': 1e-11})
            nfev_tot += int(opt.nfev)
            x_vec = opt.x
            lf = np.zeros(g.n.m, dtype=float)
            lf[pos_links] = x_vec
            cand_abs = np.array([lf[e] - sign * edge_c.get(e, 0) for e in range(g.n.m)], dtype=float)
            ex_f, _, _ = eval_side_oracle(g, a, b, den, mac, w0, sign, cand_abs, weights, b_full, Q)
            if ex_f < inc_val:
                inc_val = ex_f
                inc_abs = cand_abs

        best_side_lam[side] = inc_abs
        best_side_int[side] = [int(round(v * CERT_SCALE)) for v in inc_abs]

    res = certify_pair_dual(g, x_int, weights, Q, a, b, den, patterns, w_int, best_side_int['pos'], best_side_int['neg'], CERT_SCALE, threshold)
    used_fb = False
    if unrat(res['upper']) > unrat(m7c0['upper']):
        used_fb = True
        res['raw_upper'] = res['upper']
        res['upper'] = m7c0['upper']
        res['unclipped_upper'] = m7c0['unclipped_upper']
        res['conclusion'] = m7c0['conclusion']
    res.update(nfev=nfev_tot, cert_dps=2, product_states=nst, product_transitions=ntr,
               seconds=round(time.monotonic() - st, 4), used_fallback=used_fb, scale=CERT_SCALE)
    art = dict(patterns=[list(p) for p in patterns], w_int=w_int,
               lam_pos_int=best_side_int['pos'], lam_neg_int=best_side_int['neg'],
               scale=CERT_SCALE, used_fallback=used_fb)
    return res, art, (best_side_lam['pos'], best_side_lam['neg'])
