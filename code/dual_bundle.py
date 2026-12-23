"""Stage 7C: Signed-OD (7C-0), Link-Dual Proximal Bundle (7C-1), and
Joint Link+Window Proximal Bundle (7C-2) with exact integer full-DAG DP certification.
"""
from collections import deque
from fractions import Fraction
import time
import numpy as np
from implicit_dag import Automaton
from precision import D, adjusted, rat, unrat, slope_grid
from od_certificate import split_terms, od_extrema
from traffic_core import require

CERT_SCALE = 10**9  # Integer quantization denominator for learned continuous duals


class MultiAutomaton:
    """Aho-Corasick automaton retaining matched pattern indices per state."""
    def __init__(self, patterns):
        self.patterns = [tuple(int(e) for e in p) for p in patterns]
        self.child = [{}]
        self.fail = [0]
        self.hits = [[]]
        self.cache = {}
        for idx, pat in enumerate(self.patterns):
            s = 0
            for e in pat:
                if e not in self.child[s]:
                    self.child[s][e] = len(self.child)
                    self.child.append({})
                    self.fail.append(0)
                    self.hits.append([])
                s = self.child[s][e]
            self.hits[s].append(idx)
        dq = deque(self.child[0].values())
        while dq:
            s = dq.popleft()
            for e, v in self.child[s].items():
                f = self.fail[s]
                while f and e not in self.child[f]:
                    f = self.fail[f]
                self.fail[v] = self.child[f].get(e, 0)
                if self.hits[self.fail[v]]:
                    self.hits[v].extend(self.hits[self.fail[v]])
                dq.append(v)
        self.hits = [tuple(h) for h in self.hits]

    def step(self, s, e):
        k = (s, e)
        res = self.cache.get(k)
        if res is None:
            cs = s
            while cs and e not in self.child[cs]:
                cs = self.fail[cs]
            v = self.child[cs].get(e, 0)
            res = (v, self.hits[v])
            self.cache[k] = res
        return res


def legal_windows(n, patterns, a, b):
    """Verify every window pattern is contiguous, simple, length 3..6, excluding {a,b}."""
    seen = set()
    for p in patterns:
        t = tuple(int(e) for e in p)
        require(t not in seen, 'duplicate window pattern')
        seen.add(t)
        require(3 <= len(t) <= 6 and len(set(t)) == len(t), 'window length/simplicity')
        require(all(0 <= e < n.m for e in t) and not (a in t and b in t), 'window edge/alias')
        require(all(n.v[i] == n.u[j] for i, j in zip(t, t[1:])), 'window not contiguous')
        verts = [int(n.u[t[0]])] + [int(n.v[e]) for e in t]
        require(len(verts) == len(set(verts)), 'window repeats vertex (non-simple)')


def evaluate_7b_and_7c0(g, c, shortest, S, Q, weights, record, threshold):
    """Recompute Stage7B clipped OD-adaptive and 7C-0 unclipped signed OD-adaptive
    on the exact same slope grid with zero extra DP passes."""
    cert = record['certificate']
    a, b, den = record['a'], record['b'], int(cert['den'])
    sides = {}
    dp_calls = 0
    for side in ('pos', 'neg'):
        rows = []
        for k in slope_grid(record['slopes'][side]):
            ext, dp = od_extrema(g, adjusted(cert, c, shortest, k, side), a, b)
            dp_calls += 1
            scores = {ij: v[1] if side == 'pos' else -v[0] for ij, v in ext.items()}
            require(scores.keys() == weights.keys(), 'OD coverage mismatch')
            w_clip = sum(weights[ij] * max(0, r) for ij, r in scores.items())
            w_sign = sum(weights[ij] * r for ij, r in scores.items())
            gap = Fraction(100 * k * S, D * den * Q)
            clip_int = Fraction(100 * w_clip, D * den * Q)
            sign_int = Fraction(100 * w_sign, D * den * Q)
            rows.append(dict(
                k=k,
                clip_intercept=rat(clip_int),
                sign_intercept=rat(sign_int),
                gap=rat(gap),
                clip_bound=rat(clip_int + gap),
                sign_bound=rat(sign_int + gap),
                dp_states=dp['states'],
                dp_transitions=dp['transitions'],
            ))
        sides[side] = rows

    def pick(key):
        bp = min(sides['pos'], key=lambda r: (unrat(r[key + '_bound']), r['k']))
        bn = min(sides['neg'], key=lambda r: (unrat(r[key + '_bound']), r['k']))
        inter = unrat(bp[key + '_intercept']) + unrat(bn[key + '_intercept'])
        gap = unrat(bp['gap']) + unrat(bn['gap'])
        raw = inter + gap
        require(raw >= 0, 'negative dual bound impossible')
        upper = min(Fraction(100), raw)
        status = 'exact_zero' if upper == 0 else ('certified_below_threshold' if upper < threshold else 'not_resolved_at_threshold')
        return dict(upper=rat(upper), unclipped_upper=rat(raw), intercept=rat(inter), gap=rat(gap),
                    k_pos=bp['k'], k_neg=bn['k'], conclusion=status)

    m7b = pick('clip')
    m7c0 = pick('sign')
    require(unrat(m7c0['upper']) <= unrat(m7b['upper']), '7C-0 signed dominance failed')
    return m7b, m7c0, sides, dp_calls


def eval_side_oracle(g, a, b, den, mac, w_coef, sign, lam, weights, b_full, Q):
    """Evaluate convex dual side objective:
      F_sign(lam, w) = b_full^T lam + sum_od (q_od/Q) max_{p in P_od} [sign*(w^T M(p) - den*r(p)) - lam^T A(p)]
    Returns (f_val, g_lam, g_w) in one topological DP pass."""
    m = g.n.m
    n_w = len(w_coef)
    st_rew = [sum(w_coef[idx] for idx in hs) * sign if hs else 0.0 for hs in mac.hits]
    e_cost = [-float(lam[e]) for e in range(m)]
    flow = np.zeros(m, dtype=float)
    w_usage = np.zeros(n_w, dtype=float)
    val_sum = 0.0
    r_term = -sign * float(den)

    for i, origin, terms, order, adj, _ in g.groups['full']:
        layers = {origin: {(0, 0): (0.0, None)}}
        bp = {}
        scores = {}
        for u in order:
            layer = layers.pop(u, None)
            if not layer:
                continue
            for (st, bits), (val, parent) in layer.items():
                if parent is not None:
                    bp[(u, st, bits)] = parent
                if u in terms:
                    key = (i, u)
                    tot = val + (r_term if bits == 3 else 0.0)
                    if key not in scores or tot > scores[key][0]:
                        scores[key] = (tot, (u, st, bits))
                for e, v in adj.get(u, ()):
                    nxt, _ = mac.step(st, e)
                    nb = bits | (1 if e == a else 0) | (2 if e == b else 0)
                    cand = val + e_cost[e] + st_rew[nxt]
                    nl = layers.setdefault(v, {})
                    k2 = (nxt, nb)
                    old = nl.get(k2)
                    if old is None or cand > old[0]:
                        nl[k2] = (cand, (u, st, bits, e))
        for u in terms:
            w_od = weights[(i, u)] / Q
            tot, node = scores[(i, u)]
            val_sum += w_od * tot
            cur = node
            while cur in bp:
                pu, ps, pm, e = bp[cur]
                flow[e] += w_od
                hs = mac.hits[cur[1]]
                if hs:
                    for idx in hs:
                        w_usage[idx] += w_od
                cur = (pu, ps, pm)

    f_val = float(np.dot(b_full, lam)) + val_sum
    return f_val, b_full - flow, sign * w_usage


def exact_dual_dp(g, a, b, den, patterns, w_int, sign, lam_int, scale):
    """Exact Python-int DP for one side:
      score_od = max_{p in P_od} [sign * (sum_j w_int[j]*M_j(p) - scale*den*r(p)) - sum_{e in p} lam_int[e]]
    Zero floating-point operations."""
    ac = Automaton([(pat, sign * int(wi)) for pat, wi in zip(patterns, w_int) if int(wi) != 0])
    e_cost = [-int(v) for v in lam_int]
    r_term = -sign * int(scale) * int(den)
    scores = {}
    states = transitions = 0
    for i, origin, terms, order, adj, _ in g.groups['full']:
        layers = {origin: {(0, 0): 0}}
        for u in order:
            layer = layers.pop(u, None)
            if not layer:
                continue
            states += len(layer)
            for (st, bits), val in layer.items():
                if u in terms:
                    key = (i, u)
                    tot = val + (r_term if bits == 3 else 0)
                    if key not in scores or tot > scores[key]:
                        scores[key] = tot
                for e, v in adj.get(u, ()):
                    transitions += 1
                    nxt, win = ac.step(st, e)
                    nb = bits | (1 if e == a else 0) | (2 if e == b else 0)
                    cand = val + e_cost[e] + win
                    nl = layers.setdefault(v, {})
                    k2 = (nxt, nb)
                    if k2 not in nl or cand > nl[k2]:
                        nl[k2] = cand
        require(not layers, 'incomplete exact dual DP')
    return scores, dict(states=states, transitions=transitions, automaton_states=len(ac.child))


def certify_pair_dual(g, x, weights, Q, a, b, den, patterns, w_int, lam_pos_int, lam_neg_int, scale, threshold):
    """Certify a pair of integer link duals + shared integer window duals on the FULL DAG."""
    legal_windows(g.n, patterns, a, b)
    require(len(lam_pos_int) == g.n.m and len(lam_neg_int) == g.n.m, 'lam length')
    require(len(w_int) == len(patterns), 'window weight length')
    sc_p, dp_p = exact_dual_dp(g, a, b, den, patterns, w_int, 1, lam_pos_int, scale)
    sc_n, dp_n = exact_dual_dp(g, a, b, den, patterns, w_int, -1, lam_neg_int, scale)
    require(sc_p.keys() == weights.keys() and sc_n.keys() == weights.keys(), 'OD terminal mismatch')
    pos_links = np.flatnonzero(x > 0)
    num_p = sum(int(x[e]) * int(lam_pos_int[e]) for e in pos_links) + sum(int(weights[ij]) * int(sc_p[ij]) for ij in weights)
    num_n = sum(int(x[e]) * int(lam_neg_int[e]) for e in pos_links) + sum(int(weights[ij]) * int(sc_n[ij]) for ij in weights)
    raw = Fraction(100 * (num_p + num_n), int(den) * int(scale) * int(Q))
    require(raw >= 0, 'negative certified dual bound')
    upper = min(Fraction(100), raw)
    status = 'exact_zero' if upper == 0 else ('certified_below_threshold' if upper < threshold else 'not_resolved_at_threshold')
    return dict(
        upper=rat(upper),
        unclipped_upper=rat(raw),
        pos_num=str(num_p),
        neg_num=str(num_n),
        conclusion=status,
        dp_pos=dp_p,
        dp_neg=dp_n,
    )


def solve_prox_qp(G, e_err, mu):
    """Dual simplex QP for aggregated quadratic proximal bundle (K <= 45):
      min_{alpha in simplex} (1/(2*mu)) ||G^T alpha||_2^2 + e_err^T alpha
    Deterministic Frank-Wolfe with exact line search; zero external LP overhead."""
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


def run_link_bundle_7c1(g, x, c_price, weights, Q, record, m7c0, threshold, max_iters=60, bundle_cap=40):
    """7C-1: Fix donor windows w0, optimize lam_pos and lam_neg via Proximal Bundle."""
    st = time.monotonic()
    cert = record['certificate']
    a, b, den = record['a'], record['b'], int(cert['den'])
    edge_c, _, pat_pairs = split_terms(cert)
    patterns = [p for p, _ in pat_pairs]
    w0 = np.array([float(v) for _, v in pat_pairs], dtype=float)
    w_int = [int(v) * CERT_SCALE for _, v in pat_pairs]
    pos_links = np.flatnonzero(x > 0)
    b_full = x.astype(float) / Q

    if unrat(m7c0['upper']) == 0:
        lam_p_int = [int(round(((m7c0['k_pos'] / D) * c_price[e] - edge_c.get(e, 0)) * CERT_SCALE)) for e in range(g.n.m)]
        lam_n_int = [int(round(((m7c0['k_neg'] / D) * c_price[e] + edge_c.get(e, 0)) * CERT_SCALE)) for e in range(g.n.m)]
        res = certify_pair_dual(g, x, weights, Q, a, b, den, patterns, w_int, lam_p_int, lam_n_int, CERT_SCALE, threshold)
        res.update(iterations_pos=0, iterations_neg=0, serious_pos=0, serious_neg=0,
                   oracle_dps=0, cert_dps=2, seconds=time.monotonic() - st,
                   used_fallback=False, scale=CERT_SCALE)
        return res, dict(patterns=[list(p) for p in patterns], w_int=w_int,
                         lam_pos_int=lam_p_int, lam_neg_int=lam_n_int, scale=CERT_SCALE,
                         used_fallback=False), (
            np.array(lam_p_int, dtype=float) / CERT_SCALE,
            np.array(lam_n_int, dtype=float) / CERT_SCALE,
            w0,
        )

    mac = MultiAutomaton(patterns)
    best_lams = {}
    stats = {}
    oracle_dps = 0

    for side, sign in (('pos', 1), ('neg', -1)):
        k0 = m7c0['k_' + side]
        lam_hat = np.array([(k0 / D) * c_price[e] - sign * edge_c.get(e, 0) for e in range(g.n.m)], dtype=float)
        f_hat, g_hat, _ = eval_side_oracle(g, a, b, den, mac, w0, sign, lam_hat, weights, b_full, Q)
        oracle_dps += 1
        bundle = [(f_hat, lam_hat[pos_links].copy(), g_hat[pos_links].copy())]
        best_f, best_lam = f_hat, lam_hat.copy()
        gnorm2 = float(np.dot(g_hat[pos_links], g_hat[pos_links]))
        mu = max(1.0, gnorm2 / max(1e-7, abs(f_hat)))
        serious_cnt = 0
        it_done = 0

        for it in range(max_iters):
            it_done = it + 1
            G = np.array([bg for _, _, bg in bundle], dtype=float)
            e_err = np.array([max(0.0, f_hat - (bf + float(np.dot(bg, lam_hat[pos_links] - bl))))
                              for bf, bl, bg in bundle], dtype=float)
            d_pos, pred_chg = solve_prox_qp(G, e_err, mu)
            pred_dec = -pred_chg
            if pred_dec * 100.0 / den < 1e-9:
                break
            lam_try = lam_hat.copy()
            lam_try[pos_links] += d_pos
            f_try, g_try, _ = eval_side_oracle(g, a, b, den, mac, w0, sign, lam_try, weights, b_full, Q)
            oracle_dps += 1
            if f_try < best_f:
                best_f, best_lam = f_try, lam_try.copy()
            dec = f_hat - f_try
            if dec >= 0.1 * pred_dec and dec > 0.0:
                lam_hat, f_hat = lam_try, f_try
                serious_cnt += 1
                if dec >= 0.5 * pred_dec:
                    mu = max(1e-4, mu * 0.6)
            else:
                mu = min(1e7, mu * 2.0)
            bundle.append((f_try, lam_try[pos_links].copy(), g_try[pos_links].copy()))
            if len(bundle) > bundle_cap:
                bundle.pop(1)

        best_lams[side] = best_lam
        stats[side] = (it_done, serious_cnt)

    lam_p_int = [int(round(v * CERT_SCALE)) for v in best_lams['pos']]
    lam_n_int = [int(round(v * CERT_SCALE)) for v in best_lams['neg']]
    res = certify_pair_dual(g, x, weights, Q, a, b, den, patterns, w_int, lam_p_int, lam_n_int, CERT_SCALE, threshold)

    used_fallback = False
    if unrat(res['upper']) > unrat(m7c0['upper']):
        used_fallback = True
        res['raw_bundle_upper'] = res['upper']
        res['upper'] = m7c0['upper']
        res['unclipped_upper'] = m7c0['unclipped_upper']
        res['conclusion'] = m7c0['conclusion']

    res.update(
        iterations_pos=stats['pos'][0], iterations_neg=stats['neg'][0],
        serious_pos=stats['pos'][1], serious_neg=stats['neg'][1],
        oracle_dps=oracle_dps, cert_dps=2, seconds=time.monotonic() - st,
        used_fallback=used_fallback, scale=CERT_SCALE,
    )
    artifact = dict(patterns=[list(p) for p in patterns], w_int=w_int,
                    lam_pos_int=lam_p_int, lam_neg_int=lam_n_int, scale=CERT_SCALE,
                    used_fallback=used_fallback)
    return res, artifact, (best_lams['pos'], best_lams['neg'], w0)


def run_joint_bundle_7c2(g, x, weights, Q, record, m7c0, m7c1, warm, threshold, max_iters=40, bundle_cap=40):
    """7C-2: Jointly optimize (lam_pos, lam_neg, w_win) via Proximal Bundle,
    warm-started from 7C-1 incumbent."""
    st = time.monotonic()
    cert = record['certificate']
    a, b, den = record['a'], record['b'], int(cert['den'])
    _, _, pat_pairs = split_terms(cert)
    patterns = [p for p, _ in pat_pairs]
    lp_hat, ln_hat, w_hat = warm[0].copy(), warm[1].copy(), warm[2].copy()
    pos_links = np.flatnonzero(x > 0)
    b_full = x.astype(float) / Q
    nL = len(pos_links)
    nW = len(patterns)

    prev_best = min(unrat(m7c0['upper']), unrat(m7c1['upper']))
    if prev_best == 0 or nW == 0 or max_iters <= 0:
        lp_int = [int(round(v * CERT_SCALE)) for v in lp_hat]
        ln_int = [int(round(v * CERT_SCALE)) for v in ln_hat]
        w_int = [int(round(v * CERT_SCALE)) for v in w_hat]
        res = certify_pair_dual(g, x, weights, Q, a, b, den, patterns, w_int, lp_int, ln_int, CERT_SCALE, threshold)
        used_fallback = False
        if unrat(res['upper']) > prev_best:
            used_fallback = True
            res['raw_bundle_upper'] = res['upper']
            best_src = m7c1 if unrat(m7c1['upper']) <= unrat(m7c0['upper']) else m7c0
            res['upper'] = best_src['upper']
            res['unclipped_upper'] = best_src['unclipped_upper']
            res['conclusion'] = best_src['conclusion']
        res.update(iterations=0, serious=0, oracle_dps=0, cert_dps=2, seconds=time.monotonic() - st,
                   used_fallback=used_fallback, scale=CERT_SCALE, window_weights=[float(v) for v in w_hat])
        artifact = dict(patterns=[list(p) for p in patterns], w_int=w_int,
                        lam_pos_int=lp_int, lam_neg_int=ln_int, scale=CERT_SCALE,
                        used_fallback=used_fallback)
        return res, artifact

    mac = MultiAutomaton(patterns)
    w_scale = 0.05
    oracle_dps = 0

    def eval_joint(lp, ln, wv):
        nonlocal oracle_dps
        fp, glp, gwp = eval_side_oracle(g, a, b, den, mac, wv, 1, lp, weights, b_full, Q)
        fn, gln, gwn = eval_side_oracle(g, a, b, den, mac, wv, -1, ln, weights, b_full, Q)
        oracle_dps += 2
        vec = np.concatenate([lp[pos_links], ln[pos_links], wv / w_scale])
        grad = np.concatenate([glp[pos_links], gln[pos_links], (gwp + gwn) * w_scale])
        return fp + fn, vec, grad

    f_hat, v_hat, g_hat = eval_joint(lp_hat, ln_hat, w_hat)
    bundle = [(f_hat, v_hat.copy(), g_hat.copy())]
    best_f = f_hat
    best_lp, best_ln, best_w = lp_hat.copy(), ln_hat.copy(), w_hat.copy()
    mu = max(1.0, float(np.dot(g_hat, g_hat)) / max(1e-7, abs(f_hat)))
    serious_cnt = 0
    it_done = 0

    for it in range(max_iters):
        it_done = it + 1
        G = np.array([bg for _, _, bg in bundle], dtype=float)
        e_err = np.array([max(0.0, f_hat - (bf + float(np.dot(bg, v_hat - bv))))
                          for bf, bv, bg in bundle], dtype=float)
        dv, pred_chg = solve_prox_qp(G, e_err, mu)
        pred_dec = -pred_chg
        if pred_dec * 100.0 / den < 1e-9:
            break
        lp_try = lp_hat.copy(); lp_try[pos_links] += dv[:nL]
        ln_try = ln_hat.copy(); ln_try[pos_links] += dv[nL:2 * nL]
        w_try = w_hat + dv[2 * nL:] * w_scale
        f_try, v_try, g_try = eval_joint(lp_try, ln_try, w_try)
        if f_try < best_f:
            best_f = f_try
            best_lp, best_ln, best_w = lp_try.copy(), ln_try.copy(), w_try.copy()
        dec = f_hat - f_try
        if dec >= 0.1 * pred_dec and dec > 0.0:
            lp_hat, ln_hat, w_hat, f_hat, v_hat = lp_try, ln_try, w_try, f_try, v_try
            serious_cnt += 1
            if dec >= 0.5 * pred_dec:
                mu = max(1e-4, mu * 0.6)
        else:
            mu = min(1e7, mu * 2.0)
        bundle.append((f_try, v_try.copy(), g_try.copy()))
        if len(bundle) > bundle_cap:
            bundle.pop(1)

    lp_int = [int(round(v * CERT_SCALE)) for v in best_lp]
    ln_int = [int(round(v * CERT_SCALE)) for v in best_ln]
    w_int = [int(round(v * CERT_SCALE)) for v in best_w]
    res = certify_pair_dual(g, x, weights, Q, a, b, den, patterns, w_int, lp_int, ln_int, CERT_SCALE, threshold)

    used_fallback = False
    if unrat(res['upper']) > prev_best:
        used_fallback = True
        res['raw_bundle_upper'] = res['upper']
        best_src = m7c1 if unrat(m7c1['upper']) <= unrat(m7c0['upper']) else m7c0
        res['upper'] = best_src['upper']
        res['unclipped_upper'] = best_src['unclipped_upper']
        res['conclusion'] = best_src['conclusion']

    res.update(
        iterations=it_done, serious=serious_cnt, oracle_dps=oracle_dps, cert_dps=2,
        seconds=time.monotonic() - st, used_fallback=used_fallback, scale=CERT_SCALE,
        window_weights=[round(float(v), 6) for v in best_w],
    )
    artifact = dict(patterns=[list(p) for p in patterns], w_int=w_int,
                    lam_pos_int=lp_int, lam_neg_int=ln_int, scale=CERT_SCALE,
                    used_fallback=used_fallback)
    return res, artifact


def verify_case_independent(g, x, c_price, shortest, S, Q, weights, record, saved, threshold):
    """Independent replay of 7B, 7C-0, 7C-1, and 7C-2 using exact integer DP only.
    Does not call the bundle optimizer or float oracle."""
    require((saved['pair_id'], saved['a'], saved['b']) == (record['pair_id'], record['a'], record['b']), 'target mismatch')
    cert = record['certificate']
    a, b, den = record['a'], record['b'], int(cert['den'])
    edge_c, od_c, pat_pairs = split_terms(cert)
    patterns = [p for p, _ in pat_pairs]
    legal_windows(g.n, patterns, a, b)

    dp_checks = 0
    for tag, clipped in (('7b_od_adaptive', True), ('7c0_signed_od', False)):
        m = saved['methods'][tag]
        tot_inter = Fraction(0)
        tot_gap = Fraction(0)
        for side, sign in (('pos', 1), ('neg', -1)):
            k = int(m['k_' + side])
            ac = Automaton([(pat, sign * D * coef) for pat, coef in pat_pairs])
            e_cost = [sign * D * edge_c.get(e, 0) - k * cost for e, cost in enumerate(c_price)]
            scores = {}
            for i, origin, terms, order, adj, _ in g.groups['full']:
                layers = {origin: {(0, 0): 0}}
                for u in order:
                    layer = layers.pop(u, None)
                    if not layer:
                        continue
                    for (st, bits), val in layer.items():
                        if u in terms:
                            key = (i, u)
                            tot = val + sign * D * (od_c.get(key, 0) - den * (bits == 3)) + k * shortest[key]
                            if key not in scores or tot > scores[key]:
                                scores[key] = tot
                        for e, v in adj.get(u, ()):
                            nxt, win = ac.step(st, e)
                            nb = bits | (1 if e == a else 0) | (2 if e == b else 0)
                            cand = val + e_cost[e] + win
                            nl = layers.setdefault(v, {})
                            k2 = (nxt, nb)
                            if k2 not in nl or cand > nl[k2]:
                                nl[k2] = cand
                require(not layers, 'incomplete 7C-0 verification DP')
            dp_checks += 1
            require(scores.keys() == weights.keys(), 'OD coverage mismatch in verify')
            wsum = sum(weights[ij] * (max(0, r) if clipped else r) for ij, r in scores.items())
            tot_inter += Fraction(100 * wsum, D * den * Q)
            tot_gap += Fraction(100 * k * S, D * den * Q)
        raw = tot_inter + tot_gap
        upper = min(Fraction(100), raw)
        require(rat(upper) == m['upper'] and rat(raw) == m['unclipped_upper'], f'{tag} upper mismatch')

    for tag in ('7c1_link_bundle', '7c2_joint_bundle'):
        m = saved['methods'][tag]
        art = saved['artifacts'][tag]
        pats = [tuple(int(e) for e in p) for p in art['patterns']]
        chk = certify_pair_dual(g, x, weights, Q, a, b, den, pats, art['w_int'],
                                art['lam_pos_int'], art['lam_neg_int'], art['scale'], threshold)
        dp_checks += 2
        if art.get('used_fallback'):
            require(chk['upper'] == m['raw_bundle_upper'], f'{tag} fallback raw mismatch')
        else:
            require(chk['upper'] == m['upper'] and chk['pos_num'] == m['pos_num'] and chk['neg_num'] == m['neg_num'],
                    f'{tag} exact dual mismatch')

    u7b = unrat(saved['methods']['7b_od_adaptive']['upper'])
    u7c0 = unrat(saved['methods']['7c0_signed_od']['upper'])
    u7c1 = unrat(saved['methods']['7c1_link_bundle']['upper'])
    u7c2 = unrat(saved['methods']['7c2_joint_bundle']['upper'])
    require(u7c2 <= u7c1 <= u7c0 <= u7b, 'dominance chain 7C2 <= 7C1 <= 7C0 <= 7B violated')
    return dp_checks
