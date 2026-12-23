"""PathRisk Stage 9D: Final Audit-Closed Experimental Closure Suite (4 Tasks).
Closes ALL vulnerabilities identified across 5 rounds of forensic audits:
  - Task D1 (markov_privacy): Exact Order-Free Forward-DP Markov Moments (ZERO greedy DFS bias)
      + Single-Origin Length-Balanced Blind Windows v2 + k-Anonymity Privacy Threshold Ablation
      (k_min in {0, 10, 50} trips) + Upgraded LP-Basis Rational Witness v3 + Downstream Delay
      Variance & Tail-Risk Uncertainty on ALL 46 open scale pairs across 5 networks.
  - Task D2 (noise_ue): Equilibrium-Disciplined Sensor + OD Noise Ablation (ZERO survivorship bias)
      across 5 clean regimes: R0(0%), R1_noUE(1% link/obs, no UE), R2_UE(1% link/obs, UE=1e-4),
      R3_UE_2pct(2% link/obs, UE=1e-4), R4_OD_UE(1% link/obs + 1% OD, UE=1e-4) on 9 cases.
  - Task D3 (neareq_clean): Clean Near-Equilibrium (gap=1e-5) Cross-Check on 8 open cases
      (Anaheim, Winnipeg, Barcelona) with deterministic interiorized flow, order-free Markov moments,
      upgraded LP-basis witness v3, and 180s LP cap (zero timeouts).
  - Task D4 (bundle_fair): Leak-Free Dimensionless Fixed Bundle v2 (Kiwiel cut order fixed,
      ZERO r_ref oracle early-stopping, dimensionless K_GRID, synced fallback artifacts) vs
      Origin-Pruned Product-DAG LP+DP on 5 representative open cases (1 per network).
Zero-trust --verify-only: re-audits snapshot.npz, ref_paths conservation, recomputes order-free
Markov moments from scratch (never trusts saved counts), verifies all integer DPs & duplicate-key-safe
DAG-arc rational witnesses, and distinguishes 'all_verified' from 'verified_with_timeouts'.
"""
import os
for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[name] = '1'
import argparse, csv, json, math, time
from pathlib import Path
from fractions import Fraction
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
from traffic_core import Network, sha256, require, atomic_json, atomic_npz
from model import read, npz, identity
from precision import UNIT, PRICE, D, audit, full_graph, unrat
from od_certificate import od_weights
from stage8_core import frechet_bound, evaluate_price_tiers, certify_od_link_dual
from smooth_dual import run_fixed_bundle_od_link
from primal_witness import audit_ref_paths_conservation, verify_exact_rational_witness_od_link
from stage9b2_core import certify_fixed_window_dual, run_lp_free_window_bundle_v2
from stage9d_core import (
    MARKOV_M, dimensionless_price_info, exact_markov_turns_and_windows,
    exact_markov_coexposure_pp, prepare_network_world_9d,
    select_blind_legal_windows_v2, solve_od_lp_and_witness_v3,
    _scale_interval, certify_general_window_dual, certify_general_turn_dual,
    solve_and_certify_general_window, solve_and_certify_general_turn,
)

VERSION = '9D.1'
THRESHOLD = Fraction(1, 100000)
PRIVACY_K_MINS = (0, 10, 50)  # Minimum trip count k-anonymity thresholds for blind windows
NOISE_REGIMES = (
    ('R0_exact',    0.00, 0.00, 0.00, None),
    ('R1_1pct_noUE',0.01, 0.01, 0.00, None),
    ('R2_1pct_UE',  0.01, 0.01, 0.00, 1e-4),
    ('R3_2pct_UE',  0.02, 0.02, 0.00, 1e-4),
    ('R4_1pct_OD_UE',0.01, 0.01, 0.01, 1e-4),
)


def _u_opt(d):
    if d is None or d.get('status') != 'optimal':
        return None
    return float(unrat(d['cert_upper_pp']))


def _fmt_u(d, prec=4):
    v = _u_opt(d)
    return 'timeout' if v is None else f'{v:.{prec}g}'


def _delay_risk_metrics(xa_int, xb_int, Q_int, lo_pp, hi_pp):
    """Exact downstream unit-delay variance & dual-delay tail risk interval from [lo_pp, hi_pp]."""
    if lo_pp is None or hi_pp is None:
        return dict(var_lo=None, var_hi=None, var_ratio=None, tail_lo_pct=None, tail_hi_pct=None)
    pa = float(xa_int) / float(Q_int)
    pb = float(xb_int) / float(Q_int)
    mu = pa + pb
    p2_lo = lo_pp / 100.0
    p2_hi = hi_pp / 100.0
    # For 0/1/2 equal additive delay units: E[D] = mu, E[D^2] = p1 + 4*p2 = mu + 2*p2
    # => Var(D) = mu*(1 - mu) + 2*p2 (strictly linear increasing in p2!)
    var_lo = max(0.0, mu * (1.0 - mu) + 2.0 * p2_lo)
    var_hi = max(var_lo, mu * (1.0 - mu) + 2.0 * p2_hi)
    var_ratio = (var_hi / var_lo) if var_lo > 1e-12 else None
    # Conditional probability of suffering double delay given affected (>=1 delay): p2 / (mu - p2)
    tail_lo = 100.0 * p2_lo / max(1e-30, mu - p2_lo)
    tail_hi = 100.0 * p2_hi / max(1e-30, mu - p2_hi)
    return dict(
        var_lo=round(var_lo, 8), var_hi=round(var_hi, 8),
        var_ratio=(round(var_ratio, 4) if var_ratio is not None else None),
        tail_lo_pct=round(tail_lo, 3), tail_hi_pct=round(tail_hi, 3),
    )


def save_world_cache_9d(data_root, out_dir, net_name, regime='ref', per_lim=60.0, workers=6, require_true_interior=False):
    base = Path(out_dir) / 'snapshots' / regime / net_name
    if (base / 'vertex' / 'meta.json').exists() and (base / 'interior' / 'meta.json').exists():
        mi = read(base / 'interior' / 'meta.json')
        if require_true_interior:
            require(mi['interior_method'] != 'vertex_fallback', f'cached {net_name}/{regime} is vertex_fallback')
        return
    (sv, rpv, trv, mv), (si, rpi, tri, mi) = prepare_network_world_9d(
        data_root, net_name, mode=regime, target_gap=1e-5, per_lim=per_lim,
        workers=workers, require_true_interior=require_true_interior,
    )
    for tag, snap, rp, (tlo, thi), meta in (('vertex', sv, rpv, trv, mv), ('interior', si, rpi, tri, mi)):
        wdir = base / tag
        atomic_npz(wdir / 'snapshot.npz', **snap)
        atomic_json(wdir / 'ref_paths.json', [[int(k), list(p), int(f)] for k, p, f in rp])
        atomic_json(wdir / 'meta.json', meta)
    print(f"[PREP {regime:7s}] {net_name:22s}: gap={mi['final_gap']:.2e} routes={mi['full_dag_routes']:,} c_bar={mi['avg_trip_cost']:.3f} | "
          f"v(mix={mv['mixing_origin_nodes']}) -> i[{mi['interior_method']}](mix={mi['mixing_origin_nodes']}, "
          f"turns={mi['markov_orderfree_turns']}, rd_fb={mi['rounding_fallback_nodes']}, rel_x={mi['rel_x_diff_vs_vertex']:.2e}) ({mi['prep_seconds']:.1f}s)", flush=True)


def load_world_cache_9d(data_root, out_dir, net_name, regime='ref', world='interior', audit_paths=False):
    wdir = Path(out_dir) / 'snapshots' / regime / net_name / world
    n = Network(data_root, net_name)
    z = npz(wdir / 'snapshot.npz')
    meta = read(wdir / 'meta.json')
    q, x = z['q'], z['x']
    require(np.array_equal(audit(n, q, z['oo'], z['ee'], z['d'], z['w']), x), f'{net_name}/{regime}/{world} snapshot audit')
    g = full_graph(n, q, z['oo'], z['ee'], z['d'], x)
    c_dim, sh_dim, S_dim, c_bar = dimensionless_price_info(n, g, q, x)
    weights = od_weights(n, q)
    Q = int(q.sum())
    ref_paths = [(int(k), tuple(int(e) for e in p), int(f)) for k, p, f in read(wdir / 'ref_paths.json')]
    dag_edge_sets = [set(z['ee'][z['oo'] == k].tolist()) for k in range(n.nr)]
    if audit_paths:
        audit_ref_paths_conservation(n, ref_paths, q, x, dag_edge_sets=dag_edge_sets)
    return n, z, g, c_dim, sh_dim, S_dim, c_bar, Q, weights, ref_paths, dag_edge_sets, meta


def _verify_general_window_art(g, x_int, weights, c_dim, sh_dim, Q, a, b, patterns, win_lo_M, win_hi_M, rec, art):
    """Independent zero-LP exact Python-int verification of general window dual certificate."""
    if art is None:
        return 0, 1  # (dp_checks, timeout_count)
    dx = float(art['delta_x']); dw = float(art['delta_w']); dq = float(art['delta_q'])
    pos_links = np.flatnonzero(x_int > 0)
    x_lo_M = [0] * g.n.m; x_hi_M = [0] * g.n.m
    for e in pos_links:
        x_lo_M[int(e)], x_hi_M[int(e)] = _scale_interval((int(x_int[e]) * MARKOV_M, int(x_int[e]) * MARKOV_M), dx)
    m_lo_M = []; m_hi_M = []
    for lo_j, hi_j in zip(win_lo_M, win_hi_M):
        lo_n, hi_n = _scale_interval((lo_j, hi_j), dw)
        m_lo_M.append(lo_n); m_hi_M.append(hi_n)
    q_lo = {}; q_hi = {}
    for ij, qv in weights.items():
        if dq <= 0.0:
            q_lo[ij] = int(qv); q_hi[ij] = int(qv)
        else:
            d_q = Fraction(str(dq))
            q_lo[ij] = max(0, math.floor(Fraction(int(qv)) * (Fraction(1) - d_q)))
            q_hi[ij] = math.ceil(Fraction(int(qv)) * (Fraction(1) + d_q))
    chk = certify_general_window_dual(
        g, x_lo_M, x_hi_M, q_lo, q_hi, c_dim, sh_dim, int(art['delta_ue_int']),
        Q, a, b, patterns, m_lo_M, m_hi_M,
        art['lam_max_int'], art['mu_max_int'], int(art['gamma_max_int']),
        art['lam_min_int'], art['mu_min_int'], int(art['gamma_min_int']),
        int(art['scale']), THRESHOLD,
    )
    require(chk['upper'] == rec['cert_upper_pp'], 'general window exact DP verify mismatch')
    if rec.get('lp_width_pp') is not None:
        require(float(unrat(chk['upper'])) + 1e-5 >= float(rec['lp_width_pp']), 'general window cert < LP')
    return 2, 0


def _verify_general_turn_art(g, x_int, weights, c_dim, sh_dim, Q, a, b, tlo_M, thi_M, rec, art):
    """Independent zero-LP exact Python-int verification of general turn dual certificate."""
    if art is None:
        return 0, 1
    dx = float(art['delta_x']); dt = float(art['delta_t']); dq = float(art['delta_q'])
    pos_links = np.flatnonzero(x_int > 0)
    x_lo_M = [0] * g.n.m; x_hi_M = [0] * g.n.m
    for e in pos_links:
        x_lo_M[int(e)], x_hi_M[int(e)] = _scale_interval((int(x_int[e]) * MARKOV_M, int(x_int[e]) * MARKOV_M), dx)
    anon_set = set(tlo_M.keys())
    tl_s = {}; th_s = {}
    for t in anon_set:
        tl_s[t], th_s[t] = _scale_interval((tlo_M[t], thi_M[t]), dt)
    q_lo = {}; q_hi = {}
    for ij, qv in weights.items():
        if dq <= 0.0:
            q_lo[ij] = int(qv); q_hi[ij] = int(qv)
        else:
            d_q = Fraction(str(dq))
            q_lo[ij] = max(0, math.floor(Fraction(int(qv)) * (Fraction(1) - d_q)))
            q_hi[ij] = math.ceil(Fraction(int(qv)) * (Fraction(1) + d_q))
    tm_max = {(int(e1), int(e2)): int(v) for e1, e2, v in art['tau_max']}
    tm_min = {(int(e1), int(e2)): int(v) for e1, e2, v in art['tau_min']}
    chk = certify_general_turn_dual(
        g, x_lo_M, x_hi_M, q_lo, q_hi, c_dim, sh_dim, int(art['delta_ue_int']),
        Q, a, b, anon_set, tl_s, th_s,
        art['lam_max_int'], tm_max, int(art['gamma_max_int']),
        art['lam_min_int'], tm_min, int(art['gamma_min_int']),
        int(art['scale']), THRESHOLD,
    )
    require(chk['upper'] == rec['cert_upper_pp'], 'general turn exact DP verify mismatch')
    if rec.get('lp_width_pp') is not None:
        require(float(unrat(chk['upper'])) + 1e-5 >= float(rec['lp_width_pp']), 'general turn cert < LP')
    return 2, 0


# ---------- Task D1: Order-Free Markov + Balanced Blind Windows v2 + k-Anonymity Privacy Ablation ----------

def run_task_d1(data_root, out_dir, item, lp_time, verify=False):
    st = time.perf_counter()
    net = item['network']; pid = item['pair_id']
    a, b = int(item['a']), int(item['b'])
    rpath = Path(out_dir) / 'task_d1_markov_privacy' / f'{net}__{pid}' / 'result.json'
    n, z, g, c_dim, sh_dim, S_dim, _, Q, w, rp, dsets, _ = load_world_cache_9d(
        data_root, out_dir, net, 'ref', 'interior', audit_paths=verify
    )

    if verify:
        saved = read(rpath)
        bw = [tuple(int(e) for e in p) for p in saved['blind_windows']]
        # INDEPENDENTLY RECOMPUTE exact order-free Markov turns & windows from snapshot.npz! (ZERO trust in saved counts!)
        tlo, thi, wlo, whi = exact_markov_turns_and_windows(n, z['q'], z['oo'], z['ee'], z['w'], bw)
        dps = 0; timeouts = 0
        arts = saved['artifacts']

        # 1. Verify OD_LINK DP + DAG-arc duplicate-key-safe rational witness (with ref_paths conservation audit!)
        a0 = arts.get('od_link')
        if a0 is not None:
            c0 = certify_fixed_window_dual(g, z['x'], w, Q, a, b, [], [], a0['lam_max_int'], [], a0['lam_min_int'], [], a0['scale'], THRESHOLD)
            dps += 2
            require(c0['upper'] == saved['od_link']['cert_upper_pp'], 'D1 OD_LINK DP mismatch')
        else:
            timeouts += 1
        verify_exact_rational_witness_od_link(
            n, rp, Q, a, b, arts['od_witness'], saved['od_witness']['exact_lower_pp'],
            dag_edge_sets=dsets, q_int=z['q'], x_int=z['x'],
        )
        # 2. Verify order-free Markov ANON_TURN
        d_t, to_t = _verify_general_turn_art(g, z['x'], w, c_dim, sh_dim, Q, a, b, tlo, thi, saved['anon_turn'], arts.get('anon_turn'))
        dps += d_t; timeouts += to_t
        # 3. Verify privacy-filtered BlindWin32 for each k_min in PRIVACY_K_MINS
        for km in PRIVACY_K_MINS:
            ks = str(km)
            min_M = int(km) * UNIT * MARKOV_M
            keep_idx = [j for j in range(len(bw)) if wlo[j] >= min_M]
            pats_k = [bw[j] for j in keep_idx]
            lo_k = [wlo[j] for j in keep_idx]; hi_k = [whi[j] for j in keep_idx]
            require(saved['by_kmin'][ks]['kept_windows'] == len(pats_k), f'D1 k_min={km} kept_windows mismatch!')
            d_w, to_w = _verify_general_window_art(g, z['x'], w, c_dim, sh_dim, Q, a, b, pats_k, lo_k, hi_k,
                                                   saved['by_kmin'][ks]['win32'], arts.get(f'win32_k{km}'))
            dps += d_w; timeouts += to_w
        print(f'[VERIFIED D1] {net}/{pid} {dps} exact DPs (recomputed order-free Markov) + witness (timeouts={timeouts}) ({time.perf_counter()-st:.2f}s)', flush=True)
        return dps, 1, timeouts

    bw = select_blind_legal_windows_v2(n, g, z['q'], z['x'], a, b, K_max=32, max_h=5)
    tlo, thi, wlo, whi = exact_markov_turns_and_windows(n, z['q'], z['oo'], z['ee'], z['w'], bw)
    r_mk_pp = exact_markov_coexposure_pp(n, z['q'], z['oo'], z['ee'], z['d'], z['w'], a, b)

    od_r, od_a, pw_r, pw_a = solve_od_lp_and_witness_v3(n, g, z['x'], rp, c_dim, w, Q, a, b, THRESHOLD, lp_time=lp_time)
    tr_r, tr_a = solve_and_certify_general_turn(
        n, g, z['x'], w, c_dim, sh_dim, S_dim, Q, a, b, tlo, thi,
        delta_x=0.0, delta_t=0.0, delta_q=0.0, ue_eps=None, threshold=THRESHOLD, time_limit=lp_time,
    )

    by_kmin = {}; arts = {'od_link': od_a, 'od_witness': pw_a, 'anon_turn': tr_a}
    for km in PRIVACY_K_MINS:
        min_M = int(km) * UNIT * MARKOV_M
        keep_idx = [j for j in range(len(bw)) if wlo[j] >= min_M]
        pats_k = [bw[j] for j in keep_idx]
        lo_k = [wlo[j] for j in keep_idx]; hi_k = [whi[j] for j in keep_idx]
        if len(pats_k) == 0 and od_r['status'] == 'optimal':
            # Zero windows survive privacy filter -> exact OD_LINK result
            wr, wa = solve_and_certify_general_window(
                n, g, z['x'], w, c_dim, sh_dim, S_dim, Q, a, b, [], [], [],
                delta_x=0.0, delta_w=0.0, delta_q=0.0, ue_eps=None, threshold=THRESHOLD, time_limit=lp_time,
            )
        else:
            wr, wa = solve_and_certify_general_window(
                n, g, z['x'], w, c_dim, sh_dim, S_dim, Q, a, b, pats_k, lo_k, hi_k,
                delta_x=0.0, delta_w=0.0, delta_q=0.0, ue_eps=None, threshold=THRESHOLD, time_limit=lp_time,
            )
        by_kmin[str(km)] = dict(k_min=km, kept_windows=len(pats_k), win32=wr)
        arts[f'win32_k{km}'] = wa

    drisk = _delay_risk_metrics(int(z['x'][a]), int(z['x'][b]), Q, od_r.get('lp_lo_pp'), od_r.get('lp_hi_pp'))
    len_dist = {str(L): sum(1 for p in bw if len(p) == L) for L in (3, 4, 5)}
    out = dict(
        task='task_d1_markov_privacy', network=net, pair_id=pid, stratum=item['stratum'],
        min_hop_tight=item['min_hop_tight'], a=a, b=b,
        xa_pp=round(100.0 * int(z['x'][a]) / Q, 6), xb_pp=round(100.0 * int(z['x'][b]) / Q, 6),
        r_markov_pp=round(r_mk_pp, 8), blind_windows=[list(p) for p in bw],
        window_len_dist=len_dist, delay_risk=drisk,
        od_link=od_r, od_witness=pw_r, anon_turn=tr_r, by_kmin=by_kmin,
        artifacts=arts, wall_s=round(time.perf_counter() - st, 3),
    )
    atomic_json(rpath, out)
    print(f"[D1 MK] {net}/{pid} | OD={_fmt_u(od_r,5)} Low={float(unrat(pw_r['exact_lower_pp'])):.5g}(ok={pw_r['rational_ok']}) "
          f"r_mk={r_mk_pp:.4g} | Turn={_fmt_u(tr_r)} | "
          f"k0={_fmt_u(by_kmin['0']['win32'])}({by_kmin['0']['kept_windows']}) "
          f"k10={_fmt_u(by_kmin['10']['win32'])}({by_kmin['10']['kept_windows']}) "
          f"k50={_fmt_u(by_kmin['50']['win32'])}({by_kmin['50']['kept_windows']}) ({out['wall_s']:.1f}s)", flush=True)
    return 1, 0, 0


# ---------- Task D2: Equilibrium-Disciplined Sensor + OD Noise Ablation (ZERO Survivorship Bias) ----------

def run_task_d2(data_root, out_dir, item, lp_time, verify=False):
    st = time.perf_counter()
    net = item['network']; pid = item['pair_id']; nrole = item['noise_role']
    a, b = int(item['a']), int(item['b'])
    rpath = Path(out_dir) / 'task_d2_noise_ue' / f'{net}__{pid}' / 'result.json'
    n, z, g, c_dim, sh_dim, S_dim, _, Q, w, _, _, _ = load_world_cache_9d(
        data_root, out_dir, net, 'ref', 'interior', audit_paths=verify
    )

    if verify:
        saved = read(rpath)
        bw = [tuple(int(e) for e in p) for p in saved['blind_windows']]
        tlo, thi, wlo, whi = exact_markov_turns_and_windows(n, z['q'], z['oo'], z['ee'], z['w'], bw)
        dps = 0; timeouts = 0
        for rname, _, _, _, _ in NOISE_REGIMES:
            blk = saved['regimes'][rname]; arts = saved['artifacts'][rname]
            d1, to1 = _verify_general_window_art(g, z['x'], w, c_dim, sh_dim, Q, a, b, [], [], [], blk['od_link'], arts.get('od_link'))
            d2, to2 = _verify_general_turn_art(g, z['x'], w, c_dim, sh_dim, Q, a, b, tlo, thi, blk['anon_turn'], arts.get('anon_turn'))
            d3, to3 = _verify_general_window_art(g, z['x'], w, c_dim, sh_dim, Q, a, b, bw, wlo, whi, blk['win32'], arts.get('win32'))
            dps += d1 + d2 + d3; timeouts += to1 + to2 + to3
        print(f'[VERIFIED D2] {net}/{pid} ({nrole}) {dps} exact interval+UE integer DPs (timeouts={timeouts}) ({time.perf_counter()-st:.2f}s)', flush=True)
        return dps, 0, timeouts

    bw = select_blind_legal_windows_v2(n, g, z['q'], z['x'], a, b, K_max=32, max_h=5)
    tlo, thi, wlo, whi = exact_markov_turns_and_windows(n, z['q'], z['oo'], z['ee'], z['w'], bw)
    regimes = {}; artifacts = {}
    for rname, dx, dw, dq, ue_eps in NOISE_REGIMES:
        od_r, od_a = solve_and_certify_general_window(
            n, g, z['x'], w, c_dim, sh_dim, S_dim, Q, a, b, [], [], [],
            delta_x=dx, delta_w=0.0, delta_q=dq, ue_eps=ue_eps, threshold=THRESHOLD, time_limit=lp_time,
        )
        tr_r, tr_a = solve_and_certify_general_turn(
            n, g, z['x'], w, c_dim, sh_dim, S_dim, Q, a, b, tlo, thi,
            delta_x=dx, delta_t=dw, delta_q=dq, ue_eps=ue_eps, threshold=THRESHOLD, time_limit=lp_time,
        )
        w32_r, w32_a = solve_and_certify_general_window(
            n, g, z['x'], w, c_dim, sh_dim, S_dim, Q, a, b, bw, wlo, whi,
            delta_x=dx, delta_w=dw, delta_q=dq, ue_eps=ue_eps, threshold=THRESHOLD, time_limit=lp_time,
        )
        regimes[rname] = dict(regime=rname, delta_x=dx, delta_w=dw, delta_q=dq, ue_eps=ue_eps,
                              od_link=od_r, anon_turn=tr_r, win32=w32_r)
        artifacts[rname] = dict(od_link=od_a, anon_turn=tr_a, win32=w32_a)

    out = dict(
        task='task_d2_noise_ue', network=net, pair_id=pid, noise_role=nrole, stratum=item['stratum'],
        a=a, b=b, blind_windows=[list(p) for p in bw], regimes=regimes, artifacts=artifacts,
        wall_s=round(time.perf_counter() - st, 3),
    )
    atomic_json(rpath, out)
    r1 = regimes['R1_1pct_noUE']; r2 = regimes['R2_1pct_UE']; r4 = regimes['R4_1pct_OD_UE']
    print(f"[D2 NOISE] {net}/{pid} ({nrole:18s}) | "
          f"1%noUE(OD={_fmt_u(r1['od_link'])} W32={_fmt_u(r1['win32'])}) -> "
          f"1%UE(OD={_fmt_u(r2['od_link'])} Tr={_fmt_u(r2['anon_turn'])} W32={_fmt_u(r2['win32'])}) -> "
          f"1%+OD+UE(OD={_fmt_u(r4['od_link'])} W32={_fmt_u(r4['win32'])}) ({out['wall_s']:.1f}s)", flush=True)
    return 1, 0, 0


# ---------- Task D3: Clean Near-Equilibrium (gap=1e-5) Cross-Check (Zero Timeouts, 100% Witnesses) ----------

def run_task_d3(data_root, out_dir, item, lp_time, verify=False):
    st = time.perf_counter()
    net = item['network']; pid = item['pair_id']
    a, b = int(item['a']), int(item['b'])
    rpath = Path(out_dir) / 'task_d3_neareq' / f'{net}__{pid}' / 'result.json'
    n, z, g, c_dim, sh_dim, S_dim, _, Q, w, rp, dsets, meta = load_world_cache_9d(
        data_root, out_dir, net, 'gap_1e5', 'interior', audit_paths=verify
    )

    if verify:
        saved = read(rpath)
        bw = [tuple(int(e) for e in p) for p in saved['blind_windows']]
        tlo, thi, wlo, whi = exact_markov_turns_and_windows(n, z['q'], z['oo'], z['ee'], z['w'], bw)
        dps = 0; timeouts = 0; arts = saved['artifacts']
        a0 = arts.get('od_link')
        if a0 is not None:
            c0 = certify_fixed_window_dual(g, z['x'], w, Q, a, b, [], [], a0['lam_max_int'], [], a0['lam_min_int'], [], a0['scale'], THRESHOLD)
            dps += 2
            require(c0['upper'] == saved['od_link']['cert_upper_pp'], 'D3 OD_LINK DP mismatch')
        else:
            timeouts += 1
        verify_exact_rational_witness_od_link(
            n, rp, Q, a, b, arts['od_witness'], saved['od_witness']['exact_lower_pp'],
            dag_edge_sets=dsets, q_int=z['q'], x_int=z['x'],
        )
        d_t, to_t = _verify_general_turn_art(g, z['x'], w, c_dim, sh_dim, Q, a, b, tlo, thi, saved['anon_turn'], arts.get('anon_turn'))
        d_w16, to_w16 = _verify_general_window_art(g, z['x'], w, c_dim, sh_dim, Q, a, b, bw[:16], wlo[:16], whi[:16], saved['win16'], arts.get('win16'))
        d_w32, to_w32 = _verify_general_window_art(g, z['x'], w, c_dim, sh_dim, Q, a, b, bw, wlo, whi, saved['win32'], arts.get('win32'))
        dps += d_t + d_w16 + d_w32; timeouts += to_t + to_w16 + to_w32
        print(f'[VERIFIED D3] {net}/{pid} (gap_1e5) {dps} exact DPs + DAG-arc witness (timeouts={timeouts}) ({time.perf_counter()-st:.2f}s)', flush=True)
        return dps, 1, timeouts

    bw = select_blind_legal_windows_v2(n, g, z['q'], z['x'], a, b, K_max=32, max_h=5)
    tlo, thi, wlo, whi = exact_markov_turns_and_windows(n, z['q'], z['oo'], z['ee'], z['w'], bw)
    r_mk_pp = exact_markov_coexposure_pp(n, z['q'], z['oo'], z['ee'], z['d'], z['w'], a, b)

    od_r, od_a, pw_r, pw_a = solve_od_lp_and_witness_v3(n, g, z['x'], rp, c_dim, w, Q, a, b, THRESHOLD, lp_time=lp_time)
    tr_r, tr_a = solve_and_certify_general_turn(
        n, g, z['x'], w, c_dim, sh_dim, S_dim, Q, a, b, tlo, thi, threshold=THRESHOLD, time_limit=lp_time
    )
    w16_r, w16_a = solve_and_certify_general_window(
        n, g, z['x'], w, c_dim, sh_dim, S_dim, Q, a, b, bw[:16], wlo[:16], whi[:16], threshold=THRESHOLD, time_limit=lp_time
    )
    w32_r, w32_a = solve_and_certify_general_window(
        n, g, z['x'], w, c_dim, sh_dim, S_dim, Q, a, b, bw, wlo, whi, threshold=THRESHOLD, time_limit=lp_time
    )

    out = dict(
        task='task_d3_neareq', network=net, pair_id=pid, cohort=item['cohort'], a=a, b=b,
        final_gap=meta['final_gap'], interior_method=meta['interior_method'], r_markov_pp=round(r_mk_pp, 8),
        ref_od_pp=item['ref_od_cert_pp'], ref_turn_pp=item['ref_turn_cert_pp'], ref_win32_pp=item['ref_win32_cert_pp'],
        blind_windows=[list(p) for p in bw],
        od_link=od_r, od_witness=pw_r, anon_turn=tr_r, win16=w16_r, win32=w32_r,
        artifacts={'od_link': od_a, 'od_witness': pw_a, 'anon_turn': tr_a, 'win16': w16_a, 'win32': w32_a},
        wall_s=round(time.perf_counter() - st, 3),
    )
    atomic_json(rpath, out)
    print(f"[D3 1e-5] {net}/{pid} | OD={_fmt_u(od_r,5)} Low={float(unrat(pw_r['exact_lower_pp'])):.5g}(ok={pw_r['rational_ok']}) | "
          f"Turn={_fmt_u(tr_r)} | W16={_fmt_u(w16_r)} W32={_fmt_u(w32_r)} ({out['wall_s']:.1f}s)", flush=True)
    return 1, 0, 0


# ---------- Task D4: Leak-Free Dimensionless Fixed Bundle v2 vs Product-DAG LP Audit ----------

def run_task_d4(data_root, out_dir, item, lp_time, verify=False):
    st = time.perf_counter()
    net = item['network']; pid = item['pair_id']
    a, b = int(item['a']), int(item['b'])
    rpath = Path(out_dir) / 'task_d4_bundle_fair' / f'{net}__{pid}' / 'result.json'
    n, z, g, c_dim, sh_dim, S_dim, _, Q, w, rp, dsets, _ = load_world_cache_9d(
        data_root, out_dir, net, 'ref', 'interior', audit_paths=verify
    )

    if verify:
        saved = read(rpath)
        bw = [tuple(int(e) for e in p) for p in saved['blind_windows']]
        _, _, wlo, whi = exact_markov_turns_and_windows(n, z['q'], z['oo'], z['ee'], z['w'], bw)
        dps = 0; timeouts = 0; arts = saved['artifacts']
        # Verify OD_LINK LP + OD_Bundle v2 (leak-free!) + BlindWin16 LP
        a0 = arts.get('od_link')
        if a0 is not None:
            c0 = certify_fixed_window_dual(g, z['x'], w, Q, a, b, [], [], a0['lam_max_int'], [], a0['lam_min_int'], [], a0['scale'], THRESHOLD)
            dps += 2
            require(c0['upper'] == saved['od_link']['cert_upper_pp'], 'D4 OD_LINK DP mismatch')
        else:
            timeouts += 1
        ab = arts['od_bundle_v2']
        cb = certify_od_link_dual(g, z['x'], w, Q, a, b, ab['lam_max_int'], ab['lam_min_int'], ab['scale'], THRESHOLD)
        dps += 2
        require(cb['upper'] == saved['od_bundle_v2']['upper'], 'D4 od_bundle_v2 DP mismatch')
        d_w16, to_w16 = _verify_general_window_art(g, z['x'], w, c_dim, sh_dim, Q, a, b, bw[:16], wlo[:16], whi[:16], saved['win16_lp'], arts.get('win16_lp'))
        dps += d_w16; timeouts += to_w16
        print(f'[VERIFIED D4] {net}/{pid} {dps} exact DPs (leak-free dimensionless bundle v2) (timeouts={timeouts}) ({time.perf_counter()-st:.2f}s)', flush=True)
        return dps, 0, timeouts

    bw = select_blind_legal_windows_v2(n, g, z['q'], z['x'], a, b, K_max=16, max_h=5)
    _, _, wlo, whi = exact_markov_turns_and_windows(n, z['q'], z['oo'], z['ee'], z['w'], bw)

    t_g0 = time.perf_counter()
    m_fre = frechet_bound(z['x'], Q, a, b, THRESHOLD)
    _, _, m7c0 = evaluate_price_tiers(g, c_dim, sh_dim, S_dim, Q, w, a, b, THRESHOLD)
    grid_s = round(time.perf_counter() - t_g0, 4)

    # Leak-free Kiwiel-fixed dimensionless Fixed Bundle (r_ref=None explicitly!)
    t_b0 = time.perf_counter()
    od_b, art_b = run_fixed_bundle_od_link(g, z['x'], c_dim, w, Q, a, b, m_fre, m7c0, THRESHOLD, max_iters=60, r_ref=None)
    od_b['inc_wall_s'] = round(grid_s + (time.perf_counter() - t_b0), 4)

    od_r, od_a, _, _ = solve_od_lp_and_witness_v3(n, g, z['x'], rp, c_dim, w, Q, a, b, THRESHOLD, lp_time=lp_time)
    w16_r, w16_a = solve_and_certify_general_window(
        n, g, z['x'], w, c_dim, sh_dim, S_dim, Q, a, b, bw, wlo, whi, threshold=THRESHOLD, time_limit=lp_time
    )

    out = dict(
        task='task_d4_bundle_fair', network=net, pair_id=pid, a=a, b=b,
        blind_windows=[list(p) for p in bw], grid_s=grid_s, s7c0_dimless_pp=float(unrat(m7c0['upper'])),
        od_bundle_v2=od_b, od_link=od_r, win16_lp=w16_r,
        artifacts={'od_link': od_a, 'od_bundle_v2': art_b, 'win16_lp': w16_a},
        wall_s=round(time.perf_counter() - st, 3),
    )
    atomic_json(rpath, out)
    print(f"[D4 BUNDLE] {net}/{pid} | 7C0_dim={out['s7c0_dimless_pp']:.4g} "
          f"FixV2={float(unrat(od_b['upper'])):.5g}({od_b['inc_wall_s']:.2f}s, it={od_b['iters_max']}/{od_b['iters_min']}) | "
          f"OD_LP={_fmt_u(od_r,5)}({od_r['wall_s']:.2f}s) | Win16_LP={_fmt_u(w16_r,5)}({w16_r['wall_s']:.2f}s)", flush=True)
    return 1, 0, 0


# ---------- Summarizers ----------

def write_csv(p, rows):
    if not rows: return
    with p.open('w', newline='', encoding='utf8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def _med_clean(vals):
    v = [x for x in vals if x is not None]
    return round(float(np.median(v)), 6) if v else None


def summarize_all_9d(out_dir, tasks_run, d1_items, d2_items, d3_items, d4_items):
    sdir = Path(out_dir) / 'summary'; sdir.mkdir(exist_ok=True)
    master = dict(version=VERSION, tasks=tasks_run)

    if 'markov_privacy' in tasks_run:
        rows1 = []; by_net = {}
        for it in d1_items:
            rec = read(Path(out_dir) / 'task_d1_markov_privacy' / f"{it['network']}__{it['pair_id']}" / 'result.json')
            od = rec['od_link']; pw = rec['od_witness']; tr = rec['anon_turn']; bk = rec['by_kmin']; dr = rec['delay_risk']
            lo = od['lp_lo_pp']; hi = od['lp_hi_pp']; w = od['lp_width_pp']; r_mk = rec['r_markov_pp']
            ex_lo = float(unrat(pw['exact_lower_pp']))
            pos = ((r_mk - lo) / w) if (lo is not None and w is not None and w > 1e-9) else None
            mk_max_err = max(abs(hi - r_mk), abs(r_mk - lo)) if (lo is not None and hi is not None) else None
            mk_rel_err = (100.0 * mk_max_err / r_mk) if (mk_max_err is not None and r_mk >= 1e-7) else None
            row = dict(
                network=rec['network'], pair_id=rec['pair_id'], stratum=rec['stratum'], min_hop_tight=rec['min_hop_tight'],
                a=rec['a'], b=rec['b'], xa_pp=rec['xa_pp'], xb_pp=rec['xb_pp'],
                od_lp_lo_pp=lo, od_lp_hi_pp=hi, od_cert_pp=_u_opt(od),
                exact_lower_pp=ex_lo, witness_ok=pw['rational_ok'], witness_src=pw.get('source', ''),
                r_markov_pp=r_mk, markov_pos_in_interval=(round(pos, 4) if pos is not None else None),
                markov_max_err_pp=(round(mk_max_err, 6) if mk_max_err is not None else None),
                markov_rel_err_pct=(round(mk_rel_err, 1) if mk_rel_err is not None else None),
                turn_markov_pp=_u_opt(tr),
                win32_k0_pp=_u_opt(bk['0']['win32']), win32_k0_kept=bk['0']['kept_windows'],
                win32_k10_pp=_u_opt(bk['10']['win32']), win32_k10_kept=bk['10']['kept_windows'],
                win32_k50_pp=_u_opt(bk['50']['win32']), win32_k50_kept=bk['50']['kept_windows'],
                delay_var_lo=dr['var_lo'], delay_var_hi=dr['var_hi'], delay_var_ratio=dr['var_ratio'],
                tail_affected_lo_pct=dr['tail_lo_pct'], tail_affected_hi_pct=dr['tail_hi_pct'],
            )
            rows1.append(row)
            by_net.setdefault(rec['network'], []).append(row)
        write_csv(sdir / 'task_d1_markov_privacy.csv', rows1)

        net_rows1 = []
        for net, nrs in sorted(by_net.items()):
            net_rows1.append(dict(
                network=net, open_pairs=len(nrs),
                od_opt=sum(1 for r in nrs if r['od_cert_pp'] is not None),
                witness_ok=sum(1 for r in nrs if r['witness_ok']),
                turn_opt=sum(1 for r in nrs if r['turn_markov_pp'] is not None),
                turn_closed=sum(1 for r in nrs if r['turn_markov_pp'] is not None and r['turn_markov_pp'] < 1e-5),
                win32_k0_opt=sum(1 for r in nrs if r['win32_k0_pp'] is not None),
                win32_k0_closed=sum(1 for r in nrs if r['win32_k0_pp'] is not None and r['win32_k0_pp'] < 1e-5),
                win32_k10_closed=sum(1 for r in nrs if r['win32_k10_pp'] is not None and r['win32_k10_pp'] < 1e-5),
                win32_k50_closed=sum(1 for r in nrs if r['win32_k50_pp'] is not None and r['win32_k50_pp'] < 1e-5),
                med_k10_kept=round(float(np.median([r['win32_k10_kept'] for r in nrs])), 1),
                med_k50_kept=round(float(np.median([r['win32_k50_kept'] for r in nrs])), 1),
                strictly_interior_r_mk=sum(1 for r in nrs if r['markov_pos_in_interval'] is not None and 0.001 < r['markov_pos_in_interval'] < 0.999),
                med_delay_var_ratio=_med_clean([r['delay_var_ratio'] for r in nrs]),
            ))
        write_csv(sdir / 'task_d1_by_network.csv', net_rows1)
        master['task_d1'] = dict(
            open_pairs=len(rows1),
            od_opt=sum(1 for r in rows1 if r['od_cert_pp'] is not None),
            witness_ok=sum(1 for r in rows1 if r['witness_ok']),
            turn_closed=sum(1 for r in rows1 if r['turn_markov_pp'] is not None and r['turn_markov_pp'] < 1e-5),
            win32_k0_opt=sum(1 for r in rows1 if r['win32_k0_pp'] is not None),
            win32_k0_closed=sum(1 for r in rows1 if r['win32_k0_pp'] is not None and r['win32_k0_pp'] < 1e-5),
            win32_k10_closed=sum(1 for r in rows1 if r['win32_k10_pp'] is not None and r['win32_k10_pp'] < 1e-5),
            win32_k50_closed=sum(1 for r in rows1 if r['win32_k50_pp'] is not None and r['win32_k50_pp'] < 1e-5),
            strictly_interior_r_mk=sum(1 for r in rows1 if r['markov_pos_in_interval'] is not None and 0.001 < r['markov_pos_in_interval'] < 0.999),
        )

    if 'noise_ue' in tasks_run:
        rows2 = []; by_grp = {}
        for it in d2_items:
            rec = read(Path(out_dir) / 'task_d2_noise_ue' / f"{it['network']}__{it['pair_id']}" / 'result.json')
            for rname, _, _, _, _ in NOISE_REGIMES:
                blk = rec['regimes'][rname]
                row = dict(
                    network=rec['network'], pair_id=rec['pair_id'], noise_role=rec['noise_role'],
                    a=rec['a'], b=rec['b'], regime=rname,
                    delta_x=blk['delta_x'], delta_w=blk['delta_w'], delta_q=blk['delta_q'], ue_eps=blk['ue_eps'],
                    od_cert_pp=_u_opt(blk['od_link']), turn_cert_pp=_u_opt(blk['anon_turn']), win32_cert_pp=_u_opt(blk['win32']),
                )
                rows2.append(row)
                by_grp.setdefault((rec['noise_role'], rname), []).append(row)
        write_csv(sdir / 'task_d2_noise_cases.csv', rows2)
        agg2 = []
        for nr in ('eq_closed', 'win32_closed_open', 'win32_persist_open'):
            for rname, _, _, _, _ in NOISE_REGIMES:
                sub = by_grp.get((nr, rname), [])
                if not sub: continue
                agg2.append(dict(
                    noise_role=nr, regime=rname, cases=len(sub),
                    od_opt=sum(1 for r in sub if r['od_cert_pp'] is not None),
                    turn_opt=sum(1 for r in sub if r['turn_cert_pp'] is not None),
                    win32_opt=sum(1 for r in sub if r['win32_cert_pp'] is not None),
                    median_od_pp=_med_clean([r['od_cert_pp'] for r in sub]),
                    median_turn_pp=_med_clean([r['turn_cert_pp'] for r in sub]),
                    median_win32_pp=_med_clean([r['win32_cert_pp'] for r in sub]),
                ))
        write_csv(sdir / 'task_d2_noise_summary.csv', agg2)
        master['task_d2'] = dict(
            cases=len(d2_items), evaluations=len(rows2),
            timeouts=sum(int(r['od_cert_pp'] is None) + int(r['turn_cert_pp'] is None) + int(r['win32_cert_pp'] is None) for r in rows2),
        )

    if 'neareq_clean' in tasks_run:
        rows3 = []
        for it in d3_items:
            rec = read(Path(out_dir) / 'task_d3_neareq' / f"{it['network']}__{it['pair_id']}" / 'result.json')
            rows3.append(dict(
                network=rec['network'], pair_id=rec['pair_id'], cohort=rec['cohort'], a=rec['a'], b=rec['b'],
                final_gap=rec['final_gap'], r_markov_pp=rec['r_markov_pp'],
                ref_od_pp=rec['ref_od_pp'], neareq_od_pp=_u_opt(rec['od_link']),
                neareq_exact_lower_pp=float(unrat(rec['od_witness']['exact_lower_pp'])),
                neareq_witness_ok=rec['od_witness']['rational_ok'],
                ref_turn_pp=rec['ref_turn_pp'], neareq_turn_pp=_u_opt(rec['anon_turn']),
                neareq_win16_pp=_u_opt(rec['win16']),
                ref_win32_pp=rec['ref_win32_pp'], neareq_win32_pp=_u_opt(rec['win32']),
            ))
        write_csv(sdir / 'task_d3_neareq_1e5.csv', rows3)
        master['task_d3'] = dict(
            cases=len(rows3),
            od_opt=sum(1 for r in rows3 if r['neareq_od_pp'] is not None),
            witness_ok=sum(1 for r in rows3 if r['neareq_witness_ok']),
            win32_opt=sum(1 for r in rows3 if r['neareq_win32_pp'] is not None),
            turn_closed=sum(1 for r in rows3 if r['neareq_turn_pp'] is not None and r['neareq_turn_pp'] < 1e-5),
            win32_closed=sum(1 for r in rows3 if r['neareq_win32_pp'] is not None and r['neareq_win32_pp'] < 1e-5),
        )

    if 'bundle_fair' in tasks_run:
        rows4 = []
        for it in d4_items:
            rec = read(Path(out_dir) / 'task_d4_bundle_fair' / f"{it['network']}__{it['pair_id']}" / 'result.json')
            ob = rec['od_bundle_v2']; od = rec['od_link']; w16 = rec['win16_lp']
            rows4.append(dict(
                network=rec['network'], pair_id=rec['pair_id'], a=rec['a'], b=rec['b'],
                s7c0_dimless_pp=rec['s7c0_dimless_pp'], grid_s=rec['grid_s'],
                od_bundle_v2_pp=float(unrat(ob['upper'])), od_bundle_v2_inc_s=ob['inc_wall_s'],
                od_bundle_v2_iters=f"{ob['iters_max']}/{ob['iters_min']}", od_bundle_v2_fb=ob['used_fallback'],
                od_lp_pp=_u_opt(od), od_lp_wall_s=od['wall_s'],
                win16_lp_pp=_u_opt(w16), win16_lp_wall_s=w16['wall_s'],
            ))
        write_csv(sdir / 'task_d4_bundle_fair.csv', rows4)
        master['task_d4'] = dict(cases=len(rows4), od_opt=sum(1 for r in rows4 if r['od_lp_pp'] is not None))

    atomic_json(sdir / 'summary.json', master)
    print('[COMPLETE 9D]', json.dumps(master), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--task', choices=('all', 'markov_privacy', 'noise_ue', 'neareq_clean', 'bundle_fair'), default='all')
    p.add_argument('--data-root', type=Path, default=Path('/mnt/New_research1/Dataset/TransportationNetworks'))
    p.add_argument('--out', type=Path)
    p.add_argument('--workers', type=int, default=4, help='Default 4 avoids memory-bandwidth contention on large LPs')
    p.add_argument('--lp-time', type=float, default=180.0, help='Generous 180s LP cap eliminates Winnipeg/Barcelona timeouts')
    p.add_argument('--interior-per-lim', type=float, default=60.0)
    p.add_argument('--plan', action='store_true')
    p.add_argument('--verify-only', action='store_true')
    a = p.parse_args()
    require(1 <= a.workers <= 8, 'workers 1..8')
    a.data_root = a.data_root.resolve()
    a.out = (a.out or Path(f'outputs/stage9d_{a.task}')).resolve()

    targets = read(Path(__file__).parent / 'stage9d_targets.json')
    tasks_run = ['markov_privacy', 'noise_ue', 'neareq_clean', 'bundle_fair'] if a.task == 'all' else [a.task]
    d1_items = list(targets['scale_open_46'])
    d2_items = list(targets['noise_9'])
    d3_items = list(targets['neareq_8'])
    d4_items = list(targets['bundle_fair_5'])

    ref_nets = set(); neareq_nets = set()
    if 'markov_privacy' in tasks_run: ref_nets.update(x['network'] for x in d1_items)
    if 'noise_ue' in tasks_run: ref_nets.update(x['network'] for x in d2_items)
    if 'neareq_clean' in tasks_run: neareq_nets.update(x['network'] for x in d3_items)
    if 'bundle_fair' in tasks_run: ref_nets.update(x['network'] for x in d4_items)
    all_nets = sorted(ref_nets | neareq_nets)

    input_hashes = {'stage9d_targets.json': sha256(Path(__file__).parent / 'stage9d_targets.json')}
    for net in all_nets:
        for f in Network(a.data_root, net).files:
            input_hashes[f'{net}/{f.name}'] = sha256(f)
    contract = dict(
        version=VERSION, task=a.task, tasks_run=tasks_run,
        lp_time=a.lp_time, interior_per_lim=a.interior_per_lim,
        privacy_k_mins=list(PRIVACY_K_MINS),
        noise_regimes=[r[0] for r in NOISE_REGIMES],
        threshold=['1', '100000'], inputs=input_hashes,
        code={f.name: sha256(f) for f in sorted(Path(__file__).parent.glob('*.py'))},
    )

    print(f"[PLAN] Stage 9D (task={a.task}): tasks={tasks_run}; "
          f"D1(order-free Markov+privacy)={len(d1_items) if 'markov_privacy' in tasks_run else 0}, "
          f"D2(UE-disciplined+OD noise)={len(d2_items)*len(NOISE_REGIMES) if 'noise_ue' in tasks_run else 0} evals, "
          f"D3(clean gap=1e-5)={len(d3_items) if 'neareq_clean' in tasks_run else 0}, "
          f"D4(leak-free dimless bundle)={len(d4_items) if 'bundle_fair' in tasks_run else 0}; "
          f"lp_time={a.lp_time}s, 0 epoch; {a.workers} workers", flush=True)
    if a.plan:
        return

    a.out.mkdir(parents=True, exist_ok=True)
    mf = a.out / 'manifest.json'
    if mf.exists():
        require(read(mf) == dict(contract=contract, identity=identity(contract)), 'previous output contract differs; use --out')
    else:
        require(not a.verify_only, 'missing manifest')
        atomic_json(mf, dict(contract=contract, identity=identity(contract)))

    st = time.monotonic()
    if not a.verify_only:
        for net in sorted(ref_nets):
            save_world_cache_9d(a.data_root, a.out, net, regime='ref', per_lim=a.interior_per_lim,
                                workers=min(max(a.workers, 6), 8), require_true_interior=True)
        for net in sorted(neareq_nets):
            save_world_cache_9d(a.data_root, a.out, net, regime='gap_1e5', per_lim=a.interior_per_lim,
                                workers=min(max(a.workers, 6), 8), require_true_interior=True)

    tot_dp = 0; tot_wit = 0; tot_to = 0
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = []
        if 'markov_privacy' in tasks_run:
            for it in d1_items:
                rp = a.out / 'task_d1_markov_privacy' / f"{it['network']}__{it['pair_id']}" / 'result.json'
                if a.verify_only or not rp.exists():
                    futs.append(ex.submit(run_task_d1, a.data_root, a.out, it, a.lp_time, a.verify_only))
        if 'noise_ue' in tasks_run:
            for it in d2_items:
                rp = a.out / 'task_d2_noise_ue' / f"{it['network']}__{it['pair_id']}" / 'result.json'
                if a.verify_only or not rp.exists():
                    futs.append(ex.submit(run_task_d2, a.data_root, a.out, it, a.lp_time, a.verify_only))
        if 'neareq_clean' in tasks_run:
            for it in d3_items:
                rp = a.out / 'task_d3_neareq' / f"{it['network']}__{it['pair_id']}" / 'result.json'
                if a.verify_only or not rp.exists():
                    futs.append(ex.submit(run_task_d3, a.data_root, a.out, it, a.lp_time, a.verify_only))
        if 'bundle_fair' in tasks_run:
            for it in d4_items:
                rp = a.out / 'task_d4_bundle_fair' / f"{it['network']}__{it['pair_id']}" / 'result.json'
                if a.verify_only or not rp.exists():
                    futs.append(ex.submit(run_task_d4, a.data_root, a.out, it, a.lp_time, a.verify_only))
        for fut in as_completed(futs):
            d_cnt, w_cnt, to_cnt = fut.result()
            tot_dp += d_cnt; tot_wit += w_cnt; tot_to += to_cnt

    if a.verify_only:
        ver_status = 'all_verified' if tot_to == 0 else 'verified_with_timeouts'
        atomic_json(a.out / 'verification.json', dict(
            status=ver_status, task=a.task, dp_checks=tot_dp,
            rational_witness_audits=tot_wit, timeout_cells=tot_to,
            seconds=time.monotonic() - st, manifest_identity=identity(contract),
        ))
        print(f'[VERIFIED 9D status={ver_status}] {tot_dp} independent exact integer DPs + {tot_wit} DAG-arc rational witnesses verified (timeouts={tot_to})', flush=True)
    else:
        summarize_all_9d(a.out, tasks_run, d1_items, d2_items, d3_items, d4_items)
    print('[WALL]', round(time.monotonic() - st, 2), 'seconds', flush=True)


if __name__ == '__main__':
    main()
