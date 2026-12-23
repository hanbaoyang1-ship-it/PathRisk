"""PathRisk Stage 9C: Targeted Final Audit-Gap Closure Suite (4 Tasks).
Closes all remaining reviewer questions in a single verified, resumable run:
  - Task 1 (bcn_interior)   : Guaranteed True Interior-Point Reference for Barcelona (parallel antithetic
                              LPs, per_lim=60s) + Vertex vs Interior re-evaluation of Barcelona's
                              2 sensitivity + 8 scale open cases under blind windows.
  - Task 2 (witness_relrisk): Direct LP-Basis-Path Exact Rational Witness + Exact [lo, hi] & Relative
                              Risk Multipliers (hi/lo, width/hi, interior point-estimate max error)
                              for ALL 46 open Stage 9B-2 scale pairs + 5 Winnipeg/Barcelona sensitivity pairs.
  - Task 3 (noise)          : Exact Interval-Tolerance Measurement Noise Ablation (delta in {0, 0.5%, 1%, 2%})
                              on 9 representative cases across SiouxFalls, Anaheim, Winnipeg
                              (OD_LINK, ANON_TURN, BlindWin32), certified via pure Python-int interval DP.
  - Task 4 (neareq)         : Near-Equilibrium (BFW gap=1e-5) True Interior Cross-Check of ANON_TURN and
                              BlindWin(4,16,32) on 8 open pairs across Anaheim, Winnipeg, Barcelona.
"""
import os
for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[name] = '1'
import argparse, csv, json, time
from pathlib import Path
from fractions import Fraction
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
from traffic_core import Network, sha256, require, atomic_json, atomic_npz
from model import read, npz, identity
from precision import audit, full_graph, price_info, unrat
from od_certificate import od_weights
from stage8_core import certify_anon_turn_dual
from primal_witness import verify_exact_rational_witness_od_link
from stage9b2_core import (
    select_blind_legal_windows, compute_exact_window_counts,
    solve_and_certify_anon_turn, solve_and_certify_fixed_window,
    certify_fixed_window_dual,
)
from stage9c_core import (
    prepare_network_world_9c, solve_od_lp_and_lp_path_witness,
    interval_bounds_int, solve_and_certify_interval_window,
    solve_and_certify_interval_anon_turn, certify_interval_window_dual,
    certify_interval_anon_turn_dual,
)

VERSION = '9C.1'
THRESHOLD = Fraction(1, 100000)
NOISE_DELTAS = (0.0, 0.005, 0.01, 0.02)
WIN_KS = (4, 16, 32)


def save_world_cache(data_root, out_dir, net_name, regime='ref', per_lim=60.0, workers=6, require_true_interior=False):
    base = Path(out_dir) / 'snapshots' / regime / net_name
    if (base / 'vertex' / 'meta.json').exists() and (base / 'interior' / 'meta.json').exists():
        mi = read(base / 'interior' / 'meta.json')
        if require_true_interior:
            require(mi['interior_method'] != 'vertex_fallback', f'cached {net_name}/{regime} is vertex_fallback')
        return
    (sv, rpv, trv, mv), (si, rpi, tri, mi) = prepare_network_world_9c(
        data_root, net_name, mode=regime, target_gap=1e-5, per_lim=per_lim,
        workers=workers, require_true_interior=require_true_interior,
    )
    for tag, snap, rp, tr, meta in (('vertex', sv, rpv, trv, mv), ('interior', si, rpi, tri, mi)):
        wdir = base / tag
        atomic_npz(wdir / 'snapshot.npz', **snap)
        atomic_json(wdir / 'markov_turns.json', [[int(e1), int(e2), int(v)] for (e1, e2), v in sorted(tr.items())])
        atomic_json(wdir / 'markov_paths.json', [[int(k), list(p), int(f)] for k, p, f in rp])
        atomic_json(wdir / 'meta.json', meta)
    print(f"[PREP {regime:7s}] {net_name:22s}: gap={mi['final_gap']:.2e} routes={mi['full_dag_routes']:,} | "
          f"v(mix={mv['mixing_origin_nodes']}, turns={mv['markov_anon_turns']}) -> "
          f"i[{mi['interior_method']}](mix={mi['mixing_origin_nodes']}, turns={mi['markov_anon_turns']}, "
          f"rel_x={mi['rel_x_diff_vs_vertex']:.2e}) ({mi['prep_seconds']:.1f}s)", flush=True)


def load_world_cache(data_root, out_dir, net_name, regime='ref', world='interior'):
    wdir = Path(out_dir) / 'snapshots' / regime / net_name / world
    n = Network(data_root, net_name)
    z = npz(wdir / 'snapshot.npz')
    meta = read(wdir / 'meta.json')
    q, x = z['q'], z['x']
    require(np.array_equal(audit(n, q, z['oo'], z['ee'], z['d'], z['w']), x), f'{net_name}/{regime}/{world} audit')
    g = full_graph(n, q, z['oo'], z['ee'], z['d'], x)
    c_price, shortest, S = price_info(n, g, q, x)
    weights = od_weights(n, q)
    Q = int(q.sum())
    anon_turns = {(int(e1), int(e2)): int(v) for e1, e2, v in read(wdir / 'markov_turns.json')}
    ref_paths = [(int(k), tuple(int(e) for e in p), int(f)) for k, p, f in read(wdir / 'markov_paths.json')]
    dag_edge_sets = [set(z['ee'][z['oo'] == k].tolist()) for k in range(n.nr)]
    return n, z, g, c_price, shortest, S, Q, weights, anon_turns, ref_paths, dag_edge_sets, meta


def _u_opt(d):
    if d is None or d.get('status') != 'optimal':
        return None
    return float(unrat(d['cert_upper_pp']))


# ---------- Task 1: Barcelona True Interior vs Vertex (2 sensitivity + 8 scale open = 10 cases) ----------

def run_task1_case(data_root, out_dir, item, lp_time, verify=False):
    st = time.perf_counter()
    net = item['network']; pid = item['pair_id']; grp = item['group']
    a, b = int(item['a']), int(item['b'])
    rpath = Path(out_dir) / 'task1_bcn_interior' / f'{grp}__{pid}' / 'result.json'

    nv, zv, gv, cpv, _, _, Qv, wv, trv, rpv, dsv, _ = load_world_cache(data_root, out_dir, net, 'ref', 'vertex')
    ni, zi, gi, cpi, _, _, Qi, wi, tri, rpi, dsi, _ = load_world_cache(data_root, out_dir, net, 'ref', 'interior')

    if verify:
        saved = read(rpath)
        bw = [tuple(int(e) for e in p) for p in saved['blind_windows']]
        checks = 0
        for tag, n_w, z_w, g_w, w_w, Q_w, tr_w, rp_w, ds_w in (
            ('vertex', nv, zv, gv, wv, Qv, trv, rpv, dsv),
            ('interior', ni, zi, gi, wi, Qi, tri, rpi, dsi),
        ):
            blk = saved[tag]; arts = saved['artifacts'][tag]
            mc_all = [int(v) for v in blk['window_counts']]
            a0 = arts['od_link']
            chk0 = certify_fixed_window_dual(g_w, z_w['x'], w_w, Q_w, a, b, [], [], a0['lam_max_int'], [], a0['lam_min_int'], [], a0['scale'], THRESHOLD)
            checks += 2
            require(chk0['upper'] == blk['od_link']['cert_upper_pp'], f'T1 {tag} od mismatch')
            at = arts['anon_turn']
            tmx = {(int(e1), int(e2)): int(v) for e1, e2, v in at['tau_max']}
            tmn = {(int(e1), int(e2)): int(v) for e1, e2, v in at['tau_min']}
            chkt = certify_anon_turn_dual(g_w, z_w['x'], tr_w, w_w, Q_w, a, b, at['lam_max_int'], at['lam_min_int'], tmx, tmn, at['scale'], THRESHOLD)
            checks += 2
            require(chkt['upper'] == blk['anon_turn']['cert_upper_pp'], f'T1 {tag} turn mismatch')
            for K in WIN_KS:
                aw = arts[f'fixed_win_{K}']
                ke = len(aw['patterns'])
                chkw = certify_fixed_window_dual(g_w, z_w['x'], w_w, Q_w, a, b, bw[:ke], mc_all[:ke],
                                                 aw['lam_max_int'], aw['mu_max_int'], aw['lam_min_int'], aw['mu_min_int'], aw['scale'], THRESHOLD)
                checks += 2
                require(chkw['upper'] == blk['fixed_windows'][str(K)]['cert_upper_pp'], f'T1 {tag} win{K} mismatch')
            verify_exact_rational_witness_od_link(n_w, rp_w, Q_w, a, b, arts['od_witness'], blk['od_witness']['exact_lower_pp'],
                                                  dag_edge_sets=ds_w, q_int=z_w['q'])
        print(f'[VERIFIED T1] {net}/{grp}/{pid} {checks} exact DPs + 2 DAG-arc rational witnesses ({time.perf_counter()-st:.2f}s)', flush=True)
        return checks

    blind_wins = select_blind_legal_windows(ni, gi, zi['x'], a, b, K_max=max(WIN_KS), max_h=5)
    out = dict(task='task1_bcn_interior', group=grp, network=net, pair_id=pid, a=a, b=b,
               stratum=item.get('stratum', item.get('cohort', '')),
               blind_windows=[list(p) for p in blind_wins], artifacts={})
    for tag, n_w, z_w, g_w, cp_w, w_w, Q_w, tr_w, rp_w in (
        ('vertex', nv, zv, gv, cpv, wv, Qv, trv, rpv),
        ('interior', ni, zi, gi, cpi, wi, Qi, tri, rpi),
    ):
        mc_all = compute_exact_window_counts(rp_w, blind_wins)
        r_ref = sum(f for _, p, f in rp_w if (a in p and b in p)) / Q_w
        od_r, od_a, pw_r, pw_a = solve_od_lp_and_lp_path_witness(n_w, g_w, z_w['x'], rp_w, cp_w, w_w, Q_w, a, b, THRESHOLD, lp_time=lp_time)
        tr_r, tr_a = solve_and_certify_anon_turn(n_w, g_w, z_w['x'], tr_w, w_w, Q_w, a, b, THRESHOLD, time_limit=lp_time)
        fw_d = {}; arts = {'od_link': od_a, 'od_witness': pw_a, 'anon_turn': tr_a}
        for K in WIN_KS:
            ke = min(K, len(blind_wins))
            wr, wa = solve_and_certify_fixed_window(n_w, g_w, z_w['x'], w_w, Q_w, a, b, blind_wins[:ke], mc_all[:ke], THRESHOLD, time_limit=lp_time)
            fw_d[str(K)] = wr; arts[f'fixed_win_{K}'] = wa
        out[tag] = dict(r_ref_pp=round(r_ref * 100.0, 8), window_counts=[int(v) for v in mc_all],
                        od_link=od_r, od_witness=pw_r, anon_turn=tr_r, fixed_windows=fw_d)
        out['artifacts'][tag] = arts

    out['wall_s'] = round(time.perf_counter() - st, 3)
    atomic_json(rpath, out)
    vi = out['vertex']; ii = out['interior']
    print(f"[T1 BCN] {grp}/{pid} | OD={_u_opt(ii['od_link']):.5g} Low={float(unrat(ii['od_witness']['exact_lower_pp'])):.5g} | "
          f"V(r={vi['r_ref_pp']:.4g} Turn={_u_opt(vi['anon_turn']):.4g} W16={_u_opt(vi['fixed_windows']['16']):.4g} W32={_u_opt(vi['fixed_windows']['32']):.4g}) vs "
          f"I(r={ii['r_ref_pp']:.4g} Turn={_u_opt(ii['anon_turn']):.4g} W16={_u_opt(ii['fixed_windows']['16']):.4g} W32={_u_opt(ii['fixed_windows']['32']):.4g}) ({out['wall_s']:.1f}s)", flush=True)
    return 1


# ---------- Task 2: Direct LP-Basis Exact Rational Witness + [lo, hi] & Relative Risk Multipliers ----------

def run_task2_case(data_root, out_dir, item, lp_time, verify=False):
    st = time.perf_counter()
    net = item['network']; pid = item['pair_id']; grp = item['group']
    a, b = int(item['a']), int(item['b'])
    rpath = Path(out_dir) / 'task2_witness_relrisk' / f'{grp}__{net}__{pid}' / 'result.json'
    n, z, g, cp, _, _, Q, w, _, rp, dsets, _ = load_world_cache(data_root, out_dir, net, 'ref', 'interior')

    if verify:
        saved = read(rpath)
        a0 = saved['artifacts']['od_link']
        chk0 = certify_fixed_window_dual(g, z['x'], w, Q, a, b, [], [], a0['lam_max_int'], [], a0['lam_min_int'], [], a0['scale'], THRESHOLD)
        require(chk0['upper'] == saved['od_link']['cert_upper_pp'], 'T2 od exact DP mismatch')
        verify_exact_rational_witness_od_link(n, rp, Q, a, b, saved['artifacts']['od_witness'], saved['od_witness']['exact_lower_pp'],
                                              dag_edge_sets=dsets, q_int=z['q'])
        lo_rat = float(unrat(saved['od_witness']['exact_lower_pp']))
        require(lo_rat <= saved['od_link']['lp_width_pp'] + 1e-5, 'T2 witness > LP width')
        print(f'[VERIFIED T2] {grp}/{net}/{pid} 2 exact DPs + DAG-arc rational witness ({lo_rat:.5g} pp) ({time.perf_counter()-st:.2f}s)', flush=True)
        return 2

    r_ref_pp = 100.0 * sum(f for _, p, f in rp if (a in p and b in p)) / Q
    od_r, od_a, pw_r, pw_a = solve_od_lp_and_lp_path_witness(n, g, z['x'], rp, cp, w, Q, a, b, THRESHOLD, lp_time=lp_time)
    lo_pp = od_r['lp_lo_pp']; hi_pp = od_r['lp_hi_pp']; w_pp = od_r['lp_width_pp']
    out = dict(
        task='task2_witness_relrisk', group=grp, network=net, pair_id=pid,
        stratum=item.get('stratum', item.get('cohort', '')), min_hop_tight=item.get('min_hop_tight', -1),
        a=a, b=b, r_ref_interior_pp=round(r_ref_pp, 8),
        od_link=od_r, od_witness=pw_r,
        artifacts={'od_link': od_a, 'od_witness': pw_a},
        wall_s=round(time.perf_counter() - st, 3),
    )
    atomic_json(rpath, out)
    ex_lo = float(unrat(pw_r['exact_lower_pp']))
    cap_pct = (100.0 * ex_lo / w_pp) if (w_pp and w_pp > 1e-9) else 100.0
    print(f"[T2 WIT] {grp}/{net}/{pid}: [{lo_pp:.5g}, {hi_pp:.5g}] w={w_pp:.5g}pp | r_int={r_ref_pp:.5g}pp | "
          f"ExactLow={ex_lo:.5g}pp ({cap_pct:.1f}%, ok={pw_r['rational_ok']}, src={pw_r.get('source')}) ({out['wall_s']:.1f}s)", flush=True)
    return 1


# ---------- Task 3: Measurement Noise / Interval-Tolerance Ablation ----------

def run_task3_case(data_root, out_dir, item, lp_time, verify=False):
    st = time.perf_counter()
    net = item['network']; pid = item['pair_id']; nrole = item['noise_role']
    a, b = int(item['a']), int(item['b'])
    rpath = Path(out_dir) / 'task3_noise' / f'{net}__{pid}' / 'result.json'
    n, z, g, _, _, _, Q, w, tr, rp, _, _ = load_world_cache(data_root, out_dir, net, 'ref', 'interior')
    x_int = z['x']
    pos_links = np.flatnonzero(x_int > 0)

    if verify:
        saved = read(rpath)
        bw = [tuple(int(e) for e in p) for p in saved['blind_windows']]
        mc_all = [int(v) for v in saved['window_counts']]
        checks = 0
        for d_str, blk in saved['by_delta'].items():
            delta = float(d_str)
            x_lo = np.zeros(n.m, dtype=np.int64); x_hi = np.zeros(n.m, dtype=np.int64)
            for e in pos_links:
                x_lo[e], x_hi[e] = interval_bounds_int(int(x_int[e]), delta)
            m_lo = []; m_hi = []
            for mc in mc_all:
                lo_m, hi_m = interval_bounds_int(int(mc), delta)
                m_lo.append(lo_m); m_hi.append(hi_m)
            t_lo = {}; t_hi = {}
            for t_k, t_v in tr.items():
                t_lo[t_k], t_hi[t_k] = interval_bounds_int(int(t_v), delta)

            arts = saved['artifacts'][d_str]
            # Verify OD_LINK interval DP
            a0 = arts['od_link']
            if a0 is not None:
                c0 = certify_interval_window_dual(g, x_lo, x_hi, w, Q, a, b, [], [], [],
                                                  a0['lam_max_int'], [], a0['lam_min_int'], [], a0['scale'], THRESHOLD)
                checks += 2
                require(c0['upper'] == blk['od_link']['cert_upper_pp'], f'T3 d={d_str} od interval DP mismatch')
            # Verify ANON_TURN interval DP
            at = arts['anon_turn']
            if at is not None:
                tmx = {(int(e1), int(e2)): int(v) for e1, e2, v in at['tau_max']}
                tmn = {(int(e1), int(e2)): int(v) for e1, e2, v in at['tau_min']}
                ct = certify_interval_anon_turn_dual(g, x_lo, x_hi, tr, t_lo, t_hi, w, Q, a, b,
                                                     at['lam_max_int'], at['lam_min_int'], tmx, tmn, at['scale'], THRESHOLD)
                checks += 2
                require(ct['upper'] == blk['anon_turn']['cert_upper_pp'], f'T3 d={d_str} turn interval DP mismatch')
            # Verify BlindWin32 interval DP
            aw = arts['win32']
            if aw is not None:
                ke = len(aw['patterns'])
                cw = certify_interval_window_dual(g, x_lo, x_hi, w, Q, a, b, bw[:ke], m_lo[:ke], m_hi[:ke],
                                                  aw['lam_max_int'], aw['mu_max_int'], aw['lam_min_int'], aw['mu_min_int'], aw['scale'], THRESHOLD)
                checks += 2
                require(cw['upper'] == blk['win32']['cert_upper_pp'], f'T3 d={d_str} win32 interval DP mismatch')
        print(f'[VERIFIED T3] {net}/{pid} ({nrole}) {checks} exact interval integer DPs ({time.perf_counter()-st:.2f}s)', flush=True)
        return checks

    blind_wins = select_blind_legal_windows(n, g, x_int, a, b, K_max=32, max_h=5)
    mc_all = compute_exact_window_counts(rp, blind_wins)
    by_delta = {}; artifacts = {}
    for delta in NOISE_DELTAS:
        d_str = f'{delta:.4f}'
        od_r, od_a = solve_and_certify_interval_window(n, g, x_int, w, Q, a, b, [], [], delta, THRESHOLD, time_limit=lp_time)
        tr_r, tr_a = solve_and_certify_interval_anon_turn(n, g, x_int, tr, w, Q, a, b, delta, THRESHOLD, time_limit=lp_time)
        w32_r, w32_a = solve_and_certify_interval_window(n, g, x_int, w, Q, a, b, blind_wins, mc_all, delta, THRESHOLD, time_limit=lp_time)
        by_delta[d_str] = dict(delta=delta, od_link=od_r, anon_turn=tr_r, win32=w32_r)
        artifacts[d_str] = dict(od_link=od_a, anon_turn=tr_a, win32=w32_a)

    out = dict(
        task='task3_noise', network=net, pair_id=pid, noise_role=nrole, stratum=item['stratum'],
        a=a, b=b, blind_windows=[list(p) for p in blind_wins], window_counts=[int(v) for v in mc_all],
        by_delta=by_delta, artifacts=artifacts, wall_s=round(time.perf_counter() - st, 3),
    )
    atomic_json(rpath, out)
    d0 = by_delta['0.0000']; d2 = by_delta['0.0200']
    print(f"[T3 NOISE] {net}/{pid} ({nrole:18s}) | "
          f"d=0%: OD={_u_opt(d0['od_link']):.4g} Tr={_u_opt(d0['anon_turn']):.4g} W32={_u_opt(d0['win32']):.4g} -> "
          f"d=2%: OD={_u_opt(d2['od_link']):.4g} Tr={_u_opt(d2['anon_turn']):.4g} W32={_u_opt(d2['win32']):.4g} ({out['wall_s']:.1f}s)", flush=True)
    return 1


# ---------- Task 4: Near-Equilibrium (gap=1e-5) True Interior Cross-Check ----------

def run_task4_case(data_root, out_dir, item, lp_time, verify=False):
    st = time.perf_counter()
    net = item['network']; pid = item['pair_id']
    a, b = int(item['a']), int(item['b'])
    rpath = Path(out_dir) / 'task4_neareq_1e5' / f'{net}__{pid}' / 'result.json'
    n, z, g, cp, _, _, Q, w, tr, rp, dsets, meta = load_world_cache(data_root, out_dir, net, 'gap_1e5', 'interior')

    if verify:
        saved = read(rpath)
        bw = [tuple(int(e) for e in p) for p in saved['blind_windows']]
        mc_all = [int(v) for v in saved['window_counts']]
        arts = saved['artifacts']
        checks = 0
        a0 = arts['od_link']
        c0 = certify_fixed_window_dual(g, z['x'], w, Q, a, b, [], [], a0['lam_max_int'], [], a0['lam_min_int'], [], a0['scale'], THRESHOLD)
        checks += 2
        require(c0['upper'] == saved['od_link']['cert_upper_pp'], 'T4 od mismatch')
        at = arts['anon_turn']
        tmx = {(int(e1), int(e2)): int(v) for e1, e2, v in at['tau_max']}
        tmn = {(int(e1), int(e2)): int(v) for e1, e2, v in at['tau_min']}
        ct = certify_anon_turn_dual(g, z['x'], tr, w, Q, a, b, at['lam_max_int'], at['lam_min_int'], tmx, tmn, at['scale'], THRESHOLD)
        checks += 2
        require(ct['upper'] == saved['anon_turn']['cert_upper_pp'], 'T4 turn mismatch')
        for K in WIN_KS:
            aw = arts[f'fixed_win_{K}']
            ke = len(aw['patterns'])
            cw = certify_fixed_window_dual(g, z['x'], w, Q, a, b, bw[:ke], mc_all[:ke],
                                           aw['lam_max_int'], aw['mu_max_int'], aw['lam_min_int'], aw['mu_min_int'], aw['scale'], THRESHOLD)
            checks += 2
            require(cw['upper'] == saved['fixed_windows'][str(K)]['cert_upper_pp'], f'T4 win{K} mismatch')
        verify_exact_rational_witness_od_link(n, rp, Q, a, b, arts['od_witness'], saved['od_witness']['exact_lower_pp'],
                                              dag_edge_sets=dsets, q_int=z['q'])
        print(f'[VERIFIED T4] {net}/{pid} (gap_1e5) {checks} exact DPs + DAG-arc rational witness ({time.perf_counter()-st:.2f}s)', flush=True)
        return checks

    blind_wins = select_blind_legal_windows(n, g, z['x'], a, b, K_max=max(WIN_KS), max_h=5)
    mc_all = compute_exact_window_counts(rp, blind_wins)
    r_ref_pp = 100.0 * sum(f for _, p, f in rp if (a in p and b in p)) / Q
    od_r, od_a, pw_r, pw_a = solve_od_lp_and_lp_path_witness(n, g, z['x'], rp, cp, w, Q, a, b, THRESHOLD, lp_time=lp_time)
    tr_r, tr_a = solve_and_certify_anon_turn(n, g, z['x'], tr, w, Q, a, b, THRESHOLD, time_limit=lp_time)
    fw_d = {}; arts = {'od_link': od_a, 'od_witness': pw_a, 'anon_turn': tr_a}
    for K in WIN_KS:
        ke = min(K, len(blind_wins))
        wr, wa = solve_and_certify_fixed_window(n, g, z['x'], w, Q, a, b, blind_wins[:ke], mc_all[:ke], THRESHOLD, time_limit=lp_time)
        fw_d[str(K)] = wr; arts[f'fixed_win_{K}'] = wa

    out = dict(
        task='task4_neareq_1e5', network=net, pair_id=pid, cohort=item['cohort'], a=a, b=b,
        final_gap=meta['final_gap'], interior_method=meta['interior_method'],
        r_ref_interior_pp=round(r_ref_pp, 8),
        ref_od_cert_pp=item['ref_od_cert_pp'], ref_turn_cert_pp=item['ref_turn_cert_pp'], ref_win32_cert_pp=item['ref_win32_cert_pp'],
        blind_windows=[list(p) for p in blind_wins], window_counts=[int(v) for v in mc_all],
        od_link=od_r, od_witness=pw_r, anon_turn=tr_r, fixed_windows=fw_d,
        artifacts=arts, wall_s=round(time.perf_counter() - st, 3),
    )
    atomic_json(rpath, out)
    print(f"[T4 1e-5] {net}/{pid} (gap={meta['final_gap']:.2e}) | "
          f"OD={_u_opt(od_r):.5g} (ref {item['ref_od_cert_pp']:.5g}) Low={float(unrat(pw_r['exact_lower_pp'])):.5g} | "
          f"Turn={_u_opt(tr_r):.5g} (ref {item['ref_turn_cert_pp']:.5g}) | "
          f"W16={_u_opt(fw_d['16']):.5g} W32={_u_opt(fw_d['32']):.5g} (ref {item['ref_win32_cert_pp']:.5g}) ({out['wall_s']:.1f}s)", flush=True)
    return 1


# ---------- Summarizers ----------

def write_csv(p, rows):
    if not rows: return
    with p.open('w', newline='', encoding='utf8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def summarize_all(out_dir, tasks_run, t1_items, t2_items, t3_items, t4_items):
    sdir = Path(out_dir) / 'summary'
    sdir.mkdir(exist_ok=True)
    master = dict(version=VERSION, tasks=tasks_run)

    if 'bcn_interior' in tasks_run:
        rows1 = []
        for it in t1_items:
            rec = read(Path(out_dir) / 'task1_bcn_interior' / f"{it['group']}__{it['pair_id']}" / 'result.json')
            v = rec['vertex']; ii = rec['interior']
            rows1.append(dict(
                group=rec['group'], network=rec['network'], pair_id=rec['pair_id'], stratum=rec['stratum'],
                a=rec['a'], b=rec['b'],
                od_lp_lo_pp=ii['od_link']['lp_lo_pp'], od_lp_hi_pp=ii['od_link']['lp_hi_pp'],
                od_cert_pp=_u_opt(ii['od_link']), od_exact_lower_pp=float(unrat(ii['od_witness']['exact_lower_pp'])),
                od_witness_ok=ii['od_witness']['rational_ok'],
                r_ref_vertex_pp=v['r_ref_pp'], r_ref_interior_pp=ii['r_ref_pp'],
                turn_vertex_pp=_u_opt(v['anon_turn']), turn_interior_pp=_u_opt(ii['anon_turn']),
                win4_vertex_pp=_u_opt(v['fixed_windows']['4']), win4_interior_pp=_u_opt(ii['fixed_windows']['4']),
                win16_vertex_pp=_u_opt(v['fixed_windows']['16']), win16_interior_pp=_u_opt(ii['fixed_windows']['16']),
                win32_vertex_pp=_u_opt(v['fixed_windows']['32']), win32_interior_pp=_u_opt(ii['fixed_windows']['32']),
            ))
        write_csv(sdir / 'task1_bcn_interior.csv', rows1)
        sc8 = [r for r in rows1 if r['group'] == 'scale']
        master['task1'] = dict(
            total=len(rows1), scale_open=len(sc8),
            bcn_scale_turn_closed_vertex=sum(1 for r in sc8 if r['turn_vertex_pp'] < 1e-5),
            bcn_scale_turn_closed_interior=sum(1 for r in sc8 if r['turn_interior_pp'] < 1e-5),
            bcn_scale_win16_closed_vertex=sum(1 for r in sc8 if r['win16_vertex_pp'] < 1e-5),
            bcn_scale_win16_closed_interior=sum(1 for r in sc8 if r['win16_interior_pp'] < 1e-5),
            bcn_scale_win32_closed_vertex=sum(1 for r in sc8 if r['win32_vertex_pp'] < 1e-5),
            bcn_scale_win32_closed_interior=sum(1 for r in sc8 if r['win32_interior_pp'] < 1e-5),
            witness_ok=sum(1 for r in rows1 if r['od_witness_ok']),
        )

    if 'witness_relrisk' in tasks_run:
        rows2 = []
        by_net = {}
        for it in t2_items:
            rec = read(Path(out_dir) / 'task2_witness_relrisk' / f"{it['group']}__{it['network']}__{it['pair_id']}" / 'result.json')
            od = rec['od_link']; pw = rec['od_witness']
            lo = od['lp_lo_pp']; hi = od['lp_hi_pp']; w = od['lp_width_pp']
            r_int = rec['r_ref_interior_pp']
            ex_lo = float(unrat(pw['exact_lower_pp']))
            lo_zero = bool(lo is not None and lo < 1e-7)
            ratio_hi_lo = (hi / lo) if (lo is not None and hi is not None and lo >= 1e-7) else None
            rel_w_hi_pct = (100.0 * w / hi) if (w is not None and hi is not None and hi >= 1e-9) else None
            int_max_err = max(abs(hi - r_int), abs(r_int - lo)) if (lo is not None and hi is not None) else None
            int_under_ratio = (hi / r_int) if (hi is not None and r_int >= 1e-7) else None
            cap_pct = (100.0 * ex_lo / w) if (w is not None and w >= 1e-9) else 100.0
            row = dict(
                group=rec['group'], network=rec['network'], pair_id=rec['pair_id'],
                stratum=rec['stratum'], min_hop_tight=rec['min_hop_tight'], a=rec['a'], b=rec['b'],
                od_lp_lo_pp=lo, od_lp_hi_pp=hi, od_lp_width_pp=w, od_cert_pp=_u_opt(od),
                lo_is_zero=lo_zero, rel_ratio_hi_over_lo=ratio_hi_lo, rel_width_over_hi_pct=rel_w_hi_pct,
                r_ref_interior_pp=r_int, interior_max_abs_err_pp=int_max_err,
                interior_underest_ratio_hi_over_r=int_under_ratio,
                exact_lower_pp=ex_lo, lower_capture_pct=round(cap_pct, 3),
                rational_ok=pw['rational_ok'], witness_source=pw.get('source', ''),
                witness_nnz=pw['nnz_max'] + pw['nnz_min'], witness_sec=pw['seconds'],
            )
            rows2.append(row)
            if rec['group'] == 'scale':
                by_net.setdefault(rec['network'], []).append(row)
        write_csv(sdir / 'task2_witness_relrisk.csv', rows2)

        net_rows2 = []
        for net, nrs in sorted(by_net.items()):
            w_hi = [r['rel_width_over_hi_pct'] for r in nrs if r['rel_width_over_hi_pct'] is not None]
            net_rows2.append(dict(
                network=net, open_scale_pairs=len(nrs),
                rational_ok=sum(1 for r in nrs if r['rational_ok']),
                pos_witness=sum(1 for r in nrs if r['exact_lower_pp'] >= 1e-5),
                median_capture_pct=round(float(np.median([r['lower_capture_pct'] for r in nrs])), 2),
                lo_is_zero_cnt=sum(1 for r in nrs if r['lo_is_zero']),
                median_rel_width_over_hi_pct=round(float(np.median(w_hi)), 1) if w_hi else None,
                ge_50pct_of_hi=sum(1 for v in w_hi if v >= 50.0),
                ge_2x_hi_over_lo=sum(1 for r in nrs if r['lo_is_zero'] or (r['rel_ratio_hi_over_lo'] is not None and r['rel_ratio_hi_over_lo'] >= 2.0)),
                median_interior_max_err_pp=round(float(np.median([r['interior_max_abs_err_pp'] for r in nrs])), 5),
            ))
        write_csv(sdir / 'task2_by_network.csv', net_rows2)
        sc46 = [r for r in rows2 if r['group'] == 'scale']
        master['task2'] = dict(
            total_cases=len(rows2), scale_open=len(sc46),
            scale_rational_ok=sum(1 for r in sc46 if r['rational_ok']),
            scale_pos_witness=sum(1 for r in sc46 if r['exact_lower_pp'] >= 1e-5),
            scale_capture_ge_99=sum(1 for r in sc46 if r['lower_capture_pct'] >= 99.0),
            scale_ge_2x_hi_over_lo=sum(1 for r in sc46 if r['lo_is_zero'] or (r['rel_ratio_hi_over_lo'] is not None and r['rel_ratio_hi_over_lo'] >= 2.0)),
            sens_wpg_bcn_pos_witness=sum(1 for r in rows2 if r['group'] == 'sens' and r['exact_lower_pp'] >= 1e-5),
        )

    if 'noise' in tasks_run:
        rows3 = []
        by_delta_b = {}
        for it in t3_items:
            rec = read(Path(out_dir) / 'task3_noise' / f"{it['network']}__{it['pair_id']}" / 'result.json')
            for d_str, blk in sorted(rec['by_delta'].items()):
                row = dict(
                    network=rec['network'], pair_id=rec['pair_id'], noise_role=rec['noise_role'],
                    a=rec['a'], b=rec['b'], delta=blk['delta'], delta_pct=round(100.0 * blk['delta'], 2),
                    od_cert_pp=_u_opt(blk['od_link']), od_lp_width_pp=blk['od_link']['lp_width_pp'],
                    turn_cert_pp=_u_opt(blk['anon_turn']), turn_lp_width_pp=blk['anon_turn']['lp_width_pp'],
                    win32_cert_pp=_u_opt(blk['win32']), win32_lp_width_pp=blk['win32']['lp_width_pp'],
                )
                rows3.append(row)
                by_delta_b.setdefault((rec['noise_role'], blk['delta']), []).append(row)
        write_csv(sdir / 'task3_noise_cases.csv', rows3)
        agg3 = []
        for (nr, dl), sub in sorted(by_delta_b.items()):
            agg3.append(dict(
                noise_role=nr, delta_pct=round(100.0 * dl, 2), cases=len(sub),
                median_od_pp=round(float(np.median([r['od_cert_pp'] for r in sub if r['od_cert_pp'] is not None])), 6),
                median_turn_pp=round(float(np.median([r['turn_cert_pp'] for r in sub if r['turn_cert_pp'] is not None])), 6),
                median_win32_pp=round(float(np.median([r['win32_cert_pp'] for r in sub if r['win32_cert_pp'] is not None])), 6),
                closed_od=sum(1 for r in sub if r['od_cert_pp'] is not None and r['od_cert_pp'] < 1e-5),
                closed_win32=sum(1 for r in sub if r['win32_cert_pp'] is not None and r['win32_cert_pp'] < 1e-5),
            ))
        write_csv(sdir / 'task3_noise_by_delta.csv', agg3)
        master['task3'] = dict(cases=len(t3_items), evaluations=len(rows3))

    if 'neareq' in tasks_run:
        rows4 = []
        for it in t4_items:
            rec = read(Path(out_dir) / 'task4_neareq_1e5' / f"{it['network']}__{it['pair_id']}" / 'result.json')
            rows4.append(dict(
                network=rec['network'], pair_id=rec['pair_id'], cohort=rec['cohort'], a=rec['a'], b=rec['b'],
                final_gap=rec['final_gap'], interior_method=rec['interior_method'],
                ref_od_pp=rec['ref_od_cert_pp'], neareq_od_pp=_u_opt(rec['od_link']),
                neareq_od_lo_pp=rec['od_link']['lp_lo_pp'], neareq_od_hi_pp=rec['od_link']['lp_hi_pp'],
                neareq_exact_lower_pp=float(unrat(rec['od_witness']['exact_lower_pp'])),
                neareq_witness_ok=rec['od_witness']['rational_ok'],
                ref_turn_pp=rec['ref_turn_cert_pp'], neareq_turn_pp=_u_opt(rec['anon_turn']),
                neareq_win4_pp=_u_opt(rec['fixed_windows']['4']),
                neareq_win16_pp=_u_opt(rec['fixed_windows']['16']),
                ref_win32_pp=rec['ref_win32_cert_pp'], neareq_win32_pp=_u_opt(rec['fixed_windows']['32']),
            ))
        write_csv(sdir / 'task4_neareq_1e5.csv', rows4)
        master['task4'] = dict(
            cases=len(rows4),
            neareq_witness_ok=sum(1 for r in rows4 if r['neareq_witness_ok']),
            neareq_turn_closed=sum(1 for r in rows4 if r['neareq_turn_pp'] is not None and r['neareq_turn_pp'] < 1e-5),
            neareq_win32_closed=sum(1 for r in rows4 if r['neareq_win32_pp'] is not None and r['neareq_win32_pp'] < 1e-5),
        )

    atomic_json(sdir / 'summary.json', master)
    print('[COMPLETE 9C]', json.dumps(master), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--task', choices=('all', 'bcn_interior', 'witness_relrisk', 'noise', 'neareq'), default='all')
    p.add_argument('--data-root', type=Path, default=Path('/mnt/New_research1/Dataset/TransportationNetworks'))
    p.add_argument('--out', type=Path)
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--lp-time', type=float, default=60.0)
    p.add_argument('--interior-per-lim', type=float, default=60.0)
    p.add_argument('--plan', action='store_true')
    p.add_argument('--verify-only', action='store_true')
    a = p.parse_args()
    require(1 <= a.workers <= 8, 'workers 1..8')
    a.data_root = a.data_root.resolve()
    a.out = (a.out or Path(f'outputs/stage9c_{a.task}')).resolve()

    targets = read(Path(__file__).parent / 'stage9c_targets.json')
    tasks_run = ['bcn_interior', 'witness_relrisk', 'noise', 'neareq'] if a.task == 'all' else [a.task]

    t1_items = ([dict(group='sens', **x) for x in targets['bcn_sens_2']] +
                [dict(group='scale', **x) for x in targets['scale_open_46'] if x['network'] == 'Barcelona'])
    t2_items = ([dict(group='scale', **x) for x in targets['scale_open_46']] +
                [dict(group='sens', **x) for x in targets['sens_wpg_bcn_5']])
    t3_items = list(targets['noise_9'])
    t4_items = list(targets['neareq_8'])

    ref_nets = set()
    neareq_nets = set()
    if 'bcn_interior' in tasks_run: ref_nets.add('Barcelona')
    if 'witness_relrisk' in tasks_run: ref_nets.update(x['network'] for x in t2_items)
    if 'noise' in tasks_run: ref_nets.update(x['network'] for x in t3_items)
    if 'neareq' in tasks_run: neareq_nets.update(x['network'] for x in t4_items)
    all_nets = sorted(ref_nets | neareq_nets)

    input_hashes = {'stage9c_targets.json': sha256(Path(__file__).parent / 'stage9c_targets.json')}
    for net in all_nets:
        for f in Network(a.data_root, net).files:
            input_hashes[f'{net}/{f.name}'] = sha256(f)
    contract = dict(
        version=VERSION, task=a.task, tasks_run=tasks_run,
        lp_time=a.lp_time, interior_per_lim=a.interior_per_lim,
        threshold=['1', '100000'], inputs=input_hashes,
        code={f.name: sha256(f) for f in sorted(Path(__file__).parent.glob('*.py'))},
    )

    print(f"[PLAN] Stage 9C (task={a.task}): tasks={tasks_run}; "
          f"T1(BCN true interior)={len(t1_items) if 'bcn_interior' in tasks_run else 0}, "
          f"T2(LP-basis witness + relrisk)={len(t2_items) if 'witness_relrisk' in tasks_run else 0}, "
          f"T3(noise 4 deltas)={len(t3_items)*4 if 'noise' in tasks_run else 0} evals, "
          f"T4(near-eq 1e-5)={len(t4_items) if 'neareq' in tasks_run else 0}; 0 epoch; {a.workers} workers", flush=True)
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
    # Phase 1: Prepare snapshots in main process so fit_interior_origin_flow_parallel can use ProcessPoolExecutor safely!
    if not a.verify_only:
        for net in sorted(ref_nets):
            save_world_cache(a.data_root, a.out, net, regime='ref', per_lim=a.interior_per_lim,
                             workers=min(a.workers, 6), require_true_interior=(net == 'Barcelona'))
        for net in sorted(neareq_nets):
            save_world_cache(a.data_root, a.out, net, regime='gap_1e5', per_lim=a.interior_per_lim,
                             workers=min(a.workers, 6), require_true_interior=True)

    # Phase 2: Parallel execution or independent exact verification across all requested tasks
    tot_dp = 0
    tot_wit = 0
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = []
        if 'bcn_interior' in tasks_run:
            for it in t1_items:
                rpath = a.out / 'task1_bcn_interior' / f"{it['group']}__{it['pair_id']}" / 'result.json'
                if a.verify_only or not rpath.exists():
                    futs.append(('t1', ex.submit(run_task1_case, a.data_root, a.out, it, a.lp_time, a.verify_only)))
        if 'witness_relrisk' in tasks_run:
            for it in t2_items:
                rpath = a.out / 'task2_witness_relrisk' / f"{it['group']}__{it['network']}__{it['pair_id']}" / 'result.json'
                if a.verify_only or not rpath.exists():
                    futs.append(('t2', ex.submit(run_task2_case, a.data_root, a.out, it, a.lp_time, a.verify_only)))
        if 'noise' in tasks_run:
            for it in t3_items:
                rpath = a.out / 'task3_noise' / f"{it['network']}__{it['pair_id']}" / 'result.json'
                if a.verify_only or not rpath.exists():
                    futs.append(('t3', ex.submit(run_task3_case, a.data_root, a.out, it, a.lp_time, a.verify_only)))
        if 'neareq' in tasks_run:
            for it in t4_items:
                rpath = a.out / 'task4_neareq_1e5' / f"{it['network']}__{it['pair_id']}" / 'result.json'
                if a.verify_only or not rpath.exists():
                    futs.append(('t4', ex.submit(run_task4_case, a.data_root, a.out, it, a.lp_time, a.verify_only)))

        for tag, fut in futs:
            v = fut.result()
            if a.verify_only:
                tot_dp += v
                if tag == 't1': tot_wit += 2
                elif tag in ('t2', 't4'): tot_wit += 1

    if a.verify_only:
        atomic_json(a.out / 'verification.json', dict(
            status='all_verified', task=a.task, dp_checks=tot_dp, rational_witness_audits=tot_wit,
            seconds=time.monotonic() - st, manifest_identity=identity(contract),
        ))
        print(f'[VERIFIED ALL 9C] {tot_dp} independent exact integer DPs (incl. interval DPs) + {tot_wit} DAG-arc rational witnesses verified', flush=True)
    else:
        summarize_all(a.out, tasks_run, t1_items, t2_items, t3_items, t4_items)
    print('[WALL]', round(time.monotonic() - st, 2), 'seconds', flush=True)


if __name__ == '__main__':
    main()
