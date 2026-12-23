"""Stage 9B-2 Core: Audit-Closed Reference Worlds, Leak-Free Blind Window & Holdout Selection,
Primal-Audited Compact Product-DAG LPs, Monotonic Warm-Started Fixed Bundle, and Exact Int DP Certs.
Addresses all 5 audit findings from Stage 9B-1:
  1. True Interior-Point Origin Flow Reference (highs-ipm without crossover + antithetic convex avg fallback)
     vs Simplex-Vertex Reference sensitivity comparison.
  2. Purely Observable Blind Window Selection (ZERO access to ref_paths, w_int, or anon_turns).
  3. Purely Observable Tight-UE DAG Stratified Holdout Selection (hop bins [1-2], [3-5], [>=6] + subopt_dag).
  4. Monotonic Warm-Started LP-Free Window Fixed Bundle (bundle16 <= od_bundle guaranteed).
  5. Explicit LP Primal Residual Audit (eq_res <= 1e-6, neg_res <= 1e-7) + DAG-arc Witness Verification.
"""
from collections import defaultdict, deque
from fractions import Fraction
import math, resource, time, warnings
import numpy as np
from scipy.sparse import coo_matrix
from scipy.optimize import linprog, OptimizeWarning
from traffic_core import Network, solve, require
from risk_lp import dag_arcs, DAGObservation, observe_gap
from precision import UNIT, D, rounding, audit, full_graph, price_info, rat, unrat
from od_certificate import od_weights
from implicit_dag import Automaton
from dual_bundle import MultiAutomaton, legal_windows
from stage8_core import CERT_SCALE, certify_anon_turn_dual, frechet_bound, evaluate_price_tiers
from smooth_dual import _kiwiel_bundle_loop, run_fixed_bundle_od_link


def count_origin_mixing_stats(n, oo, ee, w_int):
    """Quantify interior density of origin-arc flow w_int."""
    by_o_in = defaultdict(lambda: defaultdict(int))
    by_o_out = defaultdict(lambda: defaultdict(int))
    pos_arcs = 0
    for k, e, f in zip(oo.tolist(), ee.tolist(), w_int.tolist()):
        if f > 0:
            pos_arcs += 1
            by_o_out[k][int(n.u[e])] += 1
            by_o_in[k][int(n.v[e])] += 1
    mix_nodes = sum(
        1 for k in by_o_in for v, ci in by_o_in[k].items()
        if ci >= 2 and by_o_out[k].get(v, 0) >= 2
    )
    branch_nodes = sum(1 for k in by_o_out for v, co in by_o_out[k].items() if co >= 2)
    return dict(positive_origin_arcs=int(pos_arcs), mixing_origin_nodes=int(mix_nodes), branch_origin_nodes=int(branch_nodes))


def markov_integer_reference(n, q_int, oo, ee, w_int):
    """Exact integer Markov-proportional reference world (dense 2D turn rounding + exact path decomp)."""
    by_o = defaultdict(list)
    for k, e, f in zip(oo.tolist(), ee.tolist(), w_int.tolist()):
        if f > 0:
            by_o[k].append((e, f))

    anon_turns = defaultdict(int)
    ref_paths = []

    for k, o0 in enumerate(n.origins):
        o = int(o0)
        inc = defaultdict(list)
        out = defaultdict(list)
        for e, f in by_o[k]:
            out[int(n.u[e])].append((e, f))
            inc[int(n.v[e])].append((e, f))

        edge_out = defaultdict(list)
        for v, in_list in inc.items():
            out_list = out.get(v, [])
            exit_f = int(q_int[o, v]) if v < n.z else 0
            cols = [(e2, int(n.v[e2]), f2) for e2, f2 in out_list]
            if exit_f > 0:
                cols.append((-1, v, exit_f))
            T = sum(f1 for _, f1 in in_list)
            require(T == sum(c[2] for c in cols), f'Markov balance mismatch at o={k}, v={v}')

            nr_m, nc_m = len(in_list), len(cols)
            A = [[0] * nc_m for _ in range(nr_m)]
            rems = []
            r_def = [f1 for _, f1 in in_list]
            c_def = [c[2] for c in cols]
            for ri, (_, f1) in enumerate(in_list):
                for ci, (_, _, g2) in enumerate(cols):
                    qv, rv = divmod(f1 * g2, T)
                    A[ri][ci] = qv
                    r_def[ri] -= qv
                    c_def[ci] -= qv
                    if rv > 0:
                        rems.append((rv, ri, ci))
            rems.sort(key=lambda x: (-x[0], x[1], x[2]))
            for _, ri, ci in rems:
                if r_def[ri] > 0 and c_def[ci] > 0:
                    add = min(r_def[ri], c_def[ci])
                    A[ri][ci] += add
                    r_def[ri] -= add
                    c_def[ci] -= add
            if any(r_def):
                ri_list = [ri for ri in range(nr_m) if r_def[ri] > 0]
                ci_list = [ci for ci in range(nc_m) if c_def[ci] > 0]
                pi = pj = 0
                while pi < len(ri_list) and pj < len(ci_list):
                    ri, ci = ri_list[pi], ci_list[pj]
                    add = min(r_def[ri], c_def[ci])
                    A[ri][ci] += add
                    r_def[ri] -= add
                    c_def[ci] -= add
                    if r_def[ri] == 0: pi += 1
                    if c_def[ci] == 0: pj += 1
            require(all(x == 0 for x in r_def) and all(x == 0 for x in c_def), '2D Markov rounding failed')

            for ri, (e1, _) in enumerate(in_list):
                for ci, (e2, dv, _) in enumerate(cols):
                    val = A[ri][ci]
                    if val > 0:
                        edge_out[e1].append([e2, dv, val])
                        if e2 >= 0:
                            anon_turns[(e1, e2)] += val

        start_edges = [[e0, f0] for e0, f0 in out.get(o, []) if f0 > 0]
        for se in start_edges:
            e0 = se[0]
            while se[1] > 0:
                cur_e = e0
                trail = []
                p_edges = [e0]
                bot = se[1]
                while True:
                    nxt_item = None
                    for item in edge_out[cur_e]:
                        if item[2] > 0:
                            nxt_item = item
                            break
                    require(nxt_item is not None, f'broken turn conservation on o={k}, e={cur_e}')
                    if nxt_item[2] < bot:
                        bot = nxt_item[2]
                    trail.append(nxt_item)
                    if nxt_item[0] < 0:
                        break
                    cur_e = nxt_item[0]
                    p_edges.append(cur_e)
                se[1] -= bot
                for item in trail:
                    item[2] -= bot
                ref_paths.append((k, tuple(p_edges), bot))

        for lst in edge_out.values():
            for item in lst:
                require(item[2] == 0, f'leftover turn flow on o={k}')

    x_exp = np.zeros(n.m, dtype=np.int64)
    np.add.at(x_exp, ee, w_int)
    x_got = np.zeros(n.m, dtype=np.int64)
    q_got = np.zeros_like(q_int)
    t_got = defaultdict(int)
    for k, p, fs in ref_paths:
        q_got[n.origins[k], int(n.v[p[-1]])] += fs
        for e in p:
            x_got[e] += fs
        for e1, e2 in zip(p, p[1:]):
            t_got[(e1, e2)] += fs
    require(np.array_equal(q_got, q_int), 'Markov ref_paths OD mismatch')
    require(np.array_equal(x_got, x_exp), 'Markov ref_paths link mismatch')
    require(dict(t_got) == dict(anon_turns), 'Markov ref_paths anon_turns mismatch')
    return ref_paths, dict(anon_turns)


def fit_interior_origin_flow(obs, lp_time=120.0, n_antithetic_pairs=6, seed=20261231):
    """Compute a genuinely interior origin-arc flow f in {A f = b, f >= 0}:
      Tier 1: HiGHS Interior-Point Method with presolve=False and run_crossover=False (analytic center).
      Tier 2: Convex average of 2*n_antithetic_pairs antithetic random-objective simplex solutions
              (strictly interior to their convex hull, guaranteed feasible).
      Tier 3: Standard feasible() vertex fallback if both fail.
    """
    A_csr = obs.A.tocsr()
    nz_rows = np.flatnonzero(np.diff(A_csr.indptr) > 0)
    # Verify any dropped zero row has zero RHS
    zero_rows = np.flatnonzero(np.diff(A_csr.indptr) == 0)
    if len(zero_rows) > 0 and float(np.max(np.abs(obs.b[zero_rows]))) > 1e-10:
        return None, dict(method='infeasible_zero_row')
    A_nz = A_csr[nz_rows, :]
    b_nz = obs.b[nz_rows]
    n_vars = A_nz.shape[1]

    # Tier 1: Analytic center via highs-ipm without crossover
    t0 = time.monotonic()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', OptimizeWarning)
            r_ipm = linprog(
                np.zeros(n_vars, dtype=float), A_eq=A_nz, b_eq=b_nz, bounds=(0.0, None),
                method='highs-ipm',
                options={
                    'threads': 1, 'presolve': False, 'run_crossover': False,
                    'time_limit': min(lp_time, 90.0),
                    'primal_feasibility_tolerance': 1e-8,
                    'dual_feasibility_tolerance': 1e-8,
                    'ipm_optimality_tolerance': 1e-10,
                },
            )
        if r_ipm.success and r_ipm.x is not None and np.all(np.isfinite(r_ipm.x)):
            flow = np.maximum(0.0, np.asarray(r_ipm.x, dtype=float)) * obs.unit
            _, aud = obs.audit_base(flow)
            if aud['ok']:
                return flow, dict(method='ipm_no_crossover', seconds=round(time.monotonic() - t0, 3), **aud)
    except Exception:
        pass

    # Tier 2: Antithetic multi-direction simplex convex average (guaranteed interior & feasible)
    t1 = time.monotonic()
    rng = np.random.default_rng(seed)
    sols = []
    per_lim = max(10.0, min(30.0, lp_time / max(2, 2 * n_antithetic_pairs)))
    for _ in range(n_antithetic_pairs):
        c_dir = rng.standard_normal(n_vars)
        for sgn in (1.0, -1.0):
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', OptimizeWarning)
                r = linprog(
                    sgn * c_dir, A_eq=A_nz, b_eq=b_nz, bounds=(0.0, None),
                    method='highs',
                    options={
                        'threads': 1, 'time_limit': per_lim,
                        'primal_feasibility_tolerance': 1e-9,
                        'dual_feasibility_tolerance': 1e-9,
                    },
                )
            if r.success and r.x is not None and np.all(np.isfinite(r.x)):
                f_cand = np.maximum(0.0, np.asarray(r.x, dtype=float)) * obs.unit
                _, aud = obs.audit_base(f_cand)
                if aud['ok']:
                    sols.append(f_cand)
    if len(sols) >= 2:
        flow_avg = np.mean(sols, axis=0)
        _, aud = obs.audit_base(flow_avg)
        if aud['ok']:
            return flow_avg, dict(method=f'antithetic_convex_avg_{len(sols)}', seconds=round(time.monotonic() - t1, 3), **aud)

    # Tier 3: Standard simplex feasible fallback
    f_v, m_v = obs.feasible(lp_time=lp_time)
    if f_v is not None:
        m_v['method'] = 'vertex_fallback'
    return f_v, m_v


def prepare_dual_reference_snapshots(data_root, net_name, ue_gap=1e-6, ue_accept=5e-6, max_iter=4000, lp_time=120.0):
    """Prepare BOTH Simplex-Vertex and True Interior-Point quantized exact snapshots for one network,
    anchored to the exact same near-UE link flow x_raw."""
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

    # 1. Vertex reference (identical to Stage 8 / 9B-1)
    f_vert, fm_v = obs.feasible(lp_time=lp_time)
    fit_mode = 'feasible_lp'
    if f_vert is None:
        f_vert, fm_v = obs.projection(lp_time=lp_time)
        fit_mode = 'projection_lp'
    require(f_vert is not None, f'{net_name} vertex DAG fit failed: {fm_v}')

    # 2. Interior reference on the exact same feasible link flow
    x_for_int = x_raw
    if fit_mode == 'projection_lp':
        x_for_int = np.bincount(ee, weights=f_vert, minlength=n.m)
    obs_int = DAGObservation(n, x_for_int, oo, ee, dist)
    f_int, fm_i = fit_interior_origin_flow(obs_int, lp_time=lp_time)
    require(f_int is not None, f'{net_name} interior DAG fit failed: {fm_i}')

    q_int = np.rint(n.qoff * UNIT).astype(np.int64)
    Q = int(q_int.sum())

    def finalize_world(f_arr, world_tag, fit_info):
        w_int, _ = rounding(n, q_int, oo, ee, dist, np.maximum(0.0, f_arr))
        x_int = audit(n, q_int, oo, ee, dist, w_int)
        drift = float(np.abs(x_int / UNIT - x_raw).sum() / max(1.0, x_raw.sum()))
        require(drift <= 1e-4, f'{net_name}/{world_tag} link drift {drift:.3e} > 1e-4')
        final_mt = observe_gap(n, x_int / UNIT)
        g = full_graph(n, q_int, oo, ee, dist, x_int)
        c_price, shortest, S = price_info(n, g, q_int, x_int)
        ref_paths, anon_turns = markov_integer_reference(n, q_int, oo, ee, w_int)
        mix_stats = count_origin_mixing_stats(n, oo, ee, w_int)
        meta = dict(
            network=net_name, world=world_tag, nodes=n.n, links=n.m, zones=n.z, origins=n.nr,
            positive_links=int(np.count_nonzero(x_int > 0)),
            full_dag_routes=int(g.counts['full']), Q=Q,
            source=source, fit_mode=fit_mode, interior_method=fit_info.get('method', 'simplex_feasible'),
            ue_iterations=ue_iters, raw_gap=raw_gap,
            final_gap=float(max(0.0, final_mt['relative_gap'])),
            quant_link_rel_l1=drift, price_slack=str(S),
            normalized_price_slack=float(S / (Q * 1e9)),
            markov_anon_turns=len(anon_turns), markov_ref_paths=len(ref_paths),
            **mix_stats,
        )
        snap = dict(q=q_int, x=x_int, oo=oo, ee=ee, d=dist, w=w_int)
        return snap, ref_paths, anon_turns, meta

    snap_v, rp_v, tr_v, meta_v = finalize_world(f_vert, 'vertex', fm_v)
    snap_i, rp_i, tr_i, meta_i = finalize_world(f_int, 'interior', fm_i)
    rel_x_diff = float(np.abs(snap_v['x'] - snap_i['x']).sum() / max(1, int(snap_v['x'].sum())))
    prep_s = round(time.monotonic() - st, 3)
    meta_v['prep_seconds'] = prep_s
    meta_i['prep_seconds'] = prep_s
    meta_i['rel_x_diff_vs_vertex'] = rel_x_diff
    meta_v['rel_x_diff_vs_interior'] = rel_x_diff
    return (snap_v, rp_v, tr_v, meta_v), (snap_i, rp_i, tr_i, meta_i)


# ---------- 100% Observable (Leak-Free) Blind Window & Stratified Holdout Selection ----------

def select_blind_legal_windows(n, g, x_int, a, b, K_max=32, max_h=5):
    """PURELY OBSERVABLE blind anonymous window selector.
    Takes ONLY (n, g, x_int, a, b) — ZERO access to ref_paths, w_int, or anon_turns!
    Builds DAG-supported consecutive edge transitions from g, expands 3..max_h contiguous
    simple windows touching a or b (NEVER both), and ranks them by observable Markov
    corridor flow estimate: x[e1] * prod_{j>=1} (x[e_{j+1}] / sum_{e' in out(v(e_j))} x[e']).
    """
    a, b = int(a), int(b)
    # 1. Extract observable DAG-valid transitions (e1, e2) from g
    fwd_trans = defaultdict(set)
    bwd_trans = defaultdict(set)
    out_flow_node = defaultdict(int)
    seen_e_at_u = defaultdict(set)
    for _, _, _, _, adj, _ in g.groups['full']:
        inc = defaultdict(list)
        for u, lst in adj.items():
            for e, v in lst:
                if e not in seen_e_at_u[u]:
                    seen_e_at_u[u].add(e)
                    out_flow_node[u] += int(x_int[e])
                inc[v].append(e)
        for v, in_es in inc.items():
            out_es = [e2 for e2, _ in adj.get(v, ())]
            for e1 in in_es:
                for e2 in out_es:
                    if e1 != e2:
                        fwd_trans[e1].add(e2)
                        bwd_trans[e2].add(e1)

    # Sort transition lists by descending observable link flow x_int (top-8 cap per edge keeps expansion instant)
    fwd_top = {e: sorted(es, key=lambda e2: (-int(x_int[e2]), e2))[:8] for e, es in fwd_trans.items()}
    bwd_top = {e: sorted(es, key=lambda e1: (-int(x_int[e1]), e1))[:8] for e, es in bwd_trans.items()}

    def obs_score(w):
        sc = float(x_int[w[0]])
        for e1, e2 in zip(w, w[1:]):
            denom = out_flow_node[int(n.v[e1])]
            if denom <= 0:
                return 0.0
            sc *= float(x_int[e2]) / float(denom)
        return sc

    def is_simple_path(w):
        verts = [int(n.u[w[0]])] + [int(n.v[e]) for e in w]
        return len(verts) == len(set(verts))

    def collect_around_anchor(anchor_e, forbid_e):
        """Enumerate all simple contiguous windows of length 3..max_h containing anchor_e
        and NOT containing forbid_e via bounded forward/backward expansion."""
        found = set()
        # Generate backward prefixes ending at anchor_e (length 1..max_h)
        bwd_chains = [(anchor_e,)]
        cur = [(anchor_e,)]
        for _ in range(max_h - 1):
            nxt = []
            for ch in cur:
                first_e = ch[0]
                for pe in bwd_top.get(first_e, ()):
                    if pe == forbid_e or pe in ch:
                        continue
                    nc = (pe,) + ch
                    if is_simple_path(nc):
                        nxt.append(nc)
                        bwd_chains.append(nc)
            cur = nxt[:64]
        # Generate forward suffixes starting at anchor_e (length 1..max_h)
        fwd_chains = [(anchor_e,)]
        cur = [(anchor_e,)]
        for _ in range(max_h - 1):
            nxt = []
            for ch in cur:
                last_e = ch[-1]
                for ne in fwd_top.get(last_e, ()):
                    if ne == forbid_e or ne in ch:
                        continue
                    nc = ch + (ne,)
                    if is_simple_path(nc):
                        nxt.append(nc)
                        fwd_chains.append(nc)
            cur = nxt[:64]
        # Combine prefix + suffix (anchor_e appears once at junction)
        for pref in bwd_chains:
            lp = len(pref)
            for suff in fwd_chains:
                tot_l = lp + len(suff) - 1
                if 3 <= tot_l <= max_h:
                    w = pref + suff[1:]
                    if is_simple_path(w):
                        found.add(w)
        return found

    cand_set = collect_around_anchor(a, b) | collect_around_anchor(b, a)

    # Secondary expansion if < K_max (corridor neighbors 1 hop away from a or b, still forbidding both a & b)
    if len(cand_set) < K_max:
        neigh = set(fwd_top.get(a, ())) | set(bwd_top.get(a, ())) | set(fwd_top.get(b, ())) | set(bwd_top.get(b, ()))
        neigh.discard(a); neigh.discard(b)
        for ne in sorted(neigh, key=lambda e: (-int(x_int[e]), e))[:12]:
            for w in collect_around_anchor(ne, -1):
                if not ((a in w) and (b in w)):
                    cand_set.add(w)
            if len(cand_set) >= K_max * 2:
                break

    ranked = sorted(cand_set, key=lambda w: (-obs_score(w), len(w), w))
    wins = ranked[:K_max]
    legal_windows(n, wins, a, b)
    return wins


def build_observable_tight_dag(g, c_price, final_gap):
    """Build observable tight-UE sub-DAG g_tight directly from (g, c_price, final_gap) — ZERO hidden flow."""
    tol_rel = max(1e-6, 20.0 * max(0.0, float(final_gap)))
    tight_groups = []
    for k, origin, terms, order, adj, _ in g.groups['full']:
        dist_c = {origin: 0}
        for u in order:
            du = dist_c.get(u)
            if du is None: continue
            for e, v in adj.get(u, ()):
                cand = du + int(c_price[e])
                if v not in dist_c or cand < dist_c[v]:
                    dist_c[v] = cand
        t_adj = defaultdict(list)
        for u in order:
            du = dist_c.get(u)
            if du is None: continue
            for e, v in adj.get(u, ()):
                dv = dist_c.get(v)
                if dv is None: continue
                tol_c = max(1000, int(tol_rel * max(1, dv)))
                if du + int(c_price[e]) <= dv + tol_c:
                    t_adj[u].append((e, v))
        # Prune to nodes that can reach a positive destination
        can_reach_term = set()
        for u in reversed(order):
            if u in terms or any(v in can_reach_term for _, v in t_adj.get(u, ())):
                can_reach_term.add(u)
        out_t = {}
        reach = {origin}
        for u in order:
            if u not in reach: continue
            out_t[u] = [(e, v) for e, v in t_adj.get(u, ()) if v in can_reach_term]
            reach.update(v for _, v in out_t[u])
        tight_groups.append((k, origin, terms, order, out_t))
    return tight_groups


def _compute_bitmask_reach(n_nodes, groups_iter):
    """Exact O(|E|) reverse-topological Python int bitmask reachability per origin."""
    reach_list = []
    edge_sets = []
    for item in groups_iter:
        order = item[3]; adj = item[4]
        rb = [0] * n_nodes
        es = set()
        for u in reversed(order):
            mask = 1 << u
            for e, v in adj.get(u, ()):
                mask |= rb[v]
                es.add(e)
            rb[u] = mask
        reach_list.append(rb)
        edge_sets.append(es)
    return reach_list, edge_sets


def _min_hop_gap(n, groups_iter, reach_list, edge_sets, a, b):
    """Exact minimum intermediate edge count between a and b across co-traversing origins (None if unreachable)."""
    best = None
    for idx, item in enumerate(groups_iter):
        es = edge_sets[idx]
        if a not in es or b not in es:
            continue
        rb = reach_list[idx]
        adj = item[4]
        for e1, e2 in ((a, b), (b, a)):
            src = int(n.v[e1]); dst = int(n.u[e2])
            if not ((rb[src] >> dst) & 1):
                continue
            if src == dst:
                # adjacent (0 intermediate edges) -> non-local forbids this
                continue
            # Quick BFS on origin's DAG for exact shortest hop distance src -> dst
            dist_h = {src: 0}
            q = deque([src])
            while q:
                u = q.popleft()
                du = dist_h[u]
                if best is not None and du >= best:
                    break
                if u == dst:
                    if best is None or du < best:
                        best = du
                    break
                for _, v in adj.get(u, ()):
                    if v not in dist_h and ((rb[v] >> dst) & 1):
                        dist_h[v] = du + 1
                        q.append(v)
    return best


def select_observable_holdout_pairs(n, g, c_price, x_int, final_gap, excluded_pairs,
                                    eq_bin_targets=(10, 10, 10), subopt_target=10, seed=20261231):
    """PURELY OBSERVABLE stratified holdout pair selector (ZERO access to ref_paths or w_int!).
    Excludes all pairs in excluded_pairs (Stage 0 + Stage 2 + Stage 8).
    Stratifies into:
      - eq_hop_1_2   : tight-UE co-traversable, min intermediate hop gap h in [1, 2]
      - eq_hop_3_5   : tight-UE co-traversable, h in [3, 5]
      - eq_hop_6_plus: tight-UE co-traversable, h >= 6
      - subopt_dag   : full-DAG co-traversable, NOT tight-UE co-traversable (negative control)
    """
    rng = np.random.default_rng(seed)
    tight_groups = build_observable_tight_dag(g, c_price, final_gap)
    t_reach, t_esets = _compute_bitmask_reach(n.n, tight_groups)
    f_reach, f_esets = _compute_bitmask_reach(n.n, g.groups['full'])

    # Map edge -> list of origins in tight and full DAGs
    e2o_t = defaultdict(list)
    for k, es in enumerate(t_esets):
        for e in es: e2o_t[e].append(k)
    e2o_f = defaultdict(list)
    for k, es in enumerate(f_esets):
        for e in es: e2o_f[e].append(k)

    pos_t_edges = sorted(e2o_t.keys())
    pos_f_edges = sorted(e2o_f.keys())

    # Candidate pool for eq_cotrav via fast origin-first random sampling (and full scan for tiny nets)
    eq_bins = {'eq_hop_1_2': [], 'eq_hop_3_5': [], 'eq_hop_6_plus': []}
    eq_need = {'eq_hop_1_2': eq_bin_targets[0], 'eq_hop_3_5': eq_bin_targets[1], 'eq_hop_6_plus': eq_bin_targets[2]}
    eq_pool = {'eq_hop_1_2': [], 'eq_hop_3_5': [], 'eq_hop_6_plus': []}
    seen_eq = set()

    # Sample co-occurring edge pairs within tight-UE origins so hit rate is ~50% even on 2800-link graphs!
    nonempty_t_origs = [k for k, es in enumerate(t_esets) if len(es) >= 2]
    orig_edge_lists = [sorted(t_esets[k]) for k in range(len(t_esets))]
    max_trials = 60000
    target_pool_each = max(30, max(eq_bin_targets) * 4)

    for _ in range(max_trials):
        if all(len(eq_pool[bn]) >= target_pool_each for bn in eq_pool):
            break
        k = nonempty_t_origs[int(rng.integers(len(nonempty_t_origs)))]
        elist = orig_edge_lists[k]
        e1 = elist[int(rng.integers(len(elist)))]
        e2 = elist[int(rng.integers(len(elist)))]
        if e1 == e2: continue
        a, b = (e1, e2) if e1 < e2 else (e2, e1)
        if (a, b) in seen_eq or (a, b) in excluded_pairs: continue
        seen_eq.add((a, b))
        if int(n.v[a]) == int(n.u[b]) or int(n.v[b]) == int(n.u[a]): continue
        # Fast bitmask check on origin k first, then full min_hop across all tight origins
        rb_k = t_reach[k]
        if not (((rb_k[int(n.v[a])] >> int(n.u[b])) & 1) or ((rb_k[int(n.v[b])] >> int(n.u[a])) & 1)):
            continue
        mh = _min_hop_gap(n, tight_groups, t_reach, t_esets, a, b)
        if mh is None or mh < 1:
            continue
        bn = 'eq_hop_1_2' if mh <= 2 else ('eq_hop_3_5' if mh <= 5 else 'eq_hop_6_plus')
        if len(eq_pool[bn]) < target_pool_each:
            eq_pool[bn].append((a, b, mh))

    # Pick stratified targets from eq_pool; spill over cleanly if a tiny net lacks long-hop pairs
    chosen = []
    chosen_set = set()
    spill = 0
    for bn in ('eq_hop_1_2', 'eq_hop_3_5', 'eq_hop_6_plus'):
        pool_b = eq_pool[bn]
        take = min(eq_need[bn], len(pool_b))
        if take < eq_need[bn]:
            spill += eq_need[bn] - take
        if take > 0:
            idxs = rng.choice(len(pool_b), size=take, replace=False)
            for idx in sorted(idxs.tolist()):
                a, b, mh = pool_b[idx]
                chosen.append(dict(stratum=bn, a=int(a), b=int(b), min_hop_tight=int(mh)))
                chosen_set.add((a, b))
    if spill > 0:
        leftover = [item for bn in ('eq_hop_3_5', 'eq_hop_1_2', 'eq_hop_6_plus')
                    for item in eq_pool[bn] if (item[0], item[1]) not in chosen_set]
        if leftover:
            take = min(spill, len(leftover))
            idxs = rng.choice(len(leftover), size=take, replace=False)
            for idx in sorted(idxs.tolist()):
                a, b, mh = leftover[idx]
                bn = 'eq_hop_1_2' if mh <= 2 else ('eq_hop_3_5' if mh <= 5 else 'eq_hop_6_plus')
                chosen.append(dict(stratum=bn, a=int(a), b=int(b), min_hop_tight=int(mh)))
                chosen_set.add((a, b))

    # Stratum 4: subopt_dag (co-traversable in full DAG g, NOT co-traversable in tight_groups)
    nonempty_f_origs = [k for k, es in enumerate(f_esets) if len(es) >= 2]
    f_edge_lists = [sorted(f_esets[k]) for k in range(len(f_esets))]
    subopt_picked = []
    seen_sub = set()
    for _ in range(40000):
        if len(subopt_picked) >= subopt_target:
            break
        k = nonempty_f_origs[int(rng.integers(len(nonempty_f_origs)))]
        elist = f_edge_lists[k]
        e1 = elist[int(rng.integers(len(elist)))]
        e2 = elist[int(rng.integers(len(elist)))]
        if e1 == e2: continue
        a, b = (e1, e2) if e1 < e2 else (e2, e1)
        if (a, b) in seen_sub or (a, b) in excluded_pairs or (a, b) in chosen_set: continue
        seen_sub.add((a, b))
        if int(n.v[a]) == int(n.u[b]) or int(n.v[b]) == int(n.u[a]): continue
        rb_f = f_reach[k]
        if not (((rb_f[int(n.v[a])] >> int(n.u[b])) & 1) or ((rb_f[int(n.v[b])] >> int(n.u[a])) & 1)):
            continue
        # Ensure NOT co-traversable in ANY tight-UE origin
        in_tight = False
        for kt in range(len(tight_groups)):
            if a in t_esets[kt] and b in t_esets[kt]:
                rbt = t_reach[kt]
                if ((rbt[int(n.v[a])] >> int(n.u[b])) & 1) or ((rbt[int(n.v[b])] >> int(n.u[a])) & 1):
                    in_tight = True
                    break
        if in_tight:
            continue
        mh_f = _min_hop_gap(n, g.groups['full'], f_reach, f_esets, a, b)
        if mh_f is not None and mh_f >= 1:
            subopt_picked.append(dict(stratum='subopt_dag', a=int(a), b=int(b), min_hop_tight=-1, min_hop_full=int(mh_f)))
            chosen_set.add((a, b))

    for item in chosen:
        item['min_hop_full'] = item['min_hop_tight']
    chosen.extend(subopt_picked)
    for idx, item in enumerate(chosen):
        item['pair_id'] = f's{idx:03d}'
        require((item['a'], item['b']) not in excluded_pairs, 'holdout overlap detected!')

    stats = dict(
        excluded_count=len(excluded_pairs),
        selected_total=len(chosen),
        by_stratum={s: sum(1 for c in chosen if c['stratum'] == s)
                    for s in ('eq_hop_1_2', 'eq_hop_3_5', 'eq_hop_6_plus', 'subopt_dag')},
    )
    return chosen, stats


# ---------- Exact Python-Int Full-DAG DP Certifiers & Primal-Audited Product-DAG LPs ----------

def compute_exact_window_counts(ref_paths, patterns):
    if not patterns:
        return []
    mac = MultiAutomaton(patterns)
    counts = [0] * len(patterns)
    for _, p, fs in ref_paths:
        s = 0
        for e in p:
            s, hits = mac.step(s, e)
            for idx in hits:
                counts[idx] += fs
    return counts


def exact_window_dp(g, a, b, patterns, sign, lam_int, mu_int, scale):
    active_pats = [(pat, -int(mv)) for pat, mv in zip(patterns, mu_int) if int(mv) != 0]
    ac = Automaton(active_pats) if active_pats else None
    win_edges = {e for pat, _ in active_pats for e in pat}
    e_cost = [-int(v) for v in lam_int]
    r_term = int(sign) * int(scale)
    scores = {}
    states = transitions = 0

    for i, origin, terms, order, adj, _ in g.groups['full']:
        o_edges = {e for lst in adj.values() for e, _ in lst}
        can_co = (a in o_edges) and (b in o_edges)
        can_w = bool(ac is not None and (o_edges & win_edges))
        if not can_co and not can_w:
            dist = {origin: 0}
            for u in order:
                val = dist.pop(u, None)
                if val is None: continue
                states += 1
                if u in terms: scores[(i, u)] = val
                for e, v in adj.get(u, ()):
                    transitions += 1
                    cand = val + e_cost[e]
                    if v not in dist or cand > dist[v]: dist[v] = cand
            require(not dist, 'incomplete 1-state exact window DP')
        else:
            layers = {origin: {(0, 0): 0}}
            for u in order:
                layer = layers.pop(u, None)
                if not layer: continue
                states += len(layer)
                for (st, bits), val in layer.items():
                    if u in terms:
                        key = (i, u)
                        tot = val + (r_term if (can_co and bits == 3) else 0)
                        if key not in scores or tot > scores[key]: scores[key] = tot
                    for e, v in adj.get(u, ()):
                        transitions += 1
                        nxt, wpen = ac.step(st, e) if can_w else (0, 0)
                        nb = (bits | (1 if e == a else 0) | (2 if e == b else 0)) if can_co else 0
                        cand = val + e_cost[e] + wpen
                        nl = layers.setdefault(v, {})
                        k2 = (nxt, nb)
                        if k2 not in nl or cand > nl[k2]: nl[k2] = cand
            require(not layers, 'incomplete product-DAG exact window DP')
    return scores, dict(states=states, transitions=transitions, ac_states=(len(ac.child) if ac else 1))


def certify_fixed_window_dual(g, x_int, weights, Q, a, b, patterns, m_counts,
                              lam_max_int, mu_max_int, lam_min_int, mu_min_int, scale, threshold):
    legal_windows(g.n, patterns, a, b)
    nW = len(patterns)
    require(len(m_counts) == nW and len(mu_max_int) == nW and len(mu_min_int) == nW, 'window dim mismatch')
    sc_max, dp_max = exact_window_dp(g, a, b, patterns, 1, lam_max_int, mu_max_int, scale)
    sc_min, dp_min = exact_window_dp(g, a, b, patterns, -1, lam_min_int, mu_min_int, scale)
    require(sc_max.keys() == weights.keys() and sc_min.keys() == weights.keys(), 'OD mismatch in fixed window cert')
    pos_links = np.flatnonzero(x_int > 0)
    num_max = (sum(int(x_int[e]) * int(lam_max_int[e]) for e in pos_links)
               + sum(int(m_counts[j]) * int(mu_max_int[j]) for j in range(nW))
               + sum(int(weights[ij]) * int(sc_max[ij]) for ij in weights))
    num_min = (sum(int(x_int[e]) * int(lam_min_int[e]) for e in pos_links)
               + sum(int(m_counts[j]) * int(mu_min_int[j]) for j in range(nW))
               + sum(int(weights[ij]) * int(sc_min[ij]) for ij in weights))
    raw = Fraction(100 * (num_max + num_min), int(scale) * int(Q))
    require(raw >= 0, f'negative certified fixed-window dual bound: {raw}')
    upper = min(Fraction(100), raw)
    status = 'exact_zero' if upper == 0 else ('certified_below_threshold' if upper < threshold else 'not_resolved_at_threshold')
    return dict(upper=rat(upper), unclipped_upper=rat(raw), conclusion=status,
                max_num=str(num_max), min_num=str(num_min), dp_max=dp_max, dp_min=dp_min)


def certify_paired_window_dual(g, x_int, weights, Q, a, b, patterns,
                               lam_pos_int, lam_neg_int, mu_shared_int, scale, threshold):
    legal_windows(g.n, patterns, a, b)
    nW = len(patterns)
    require(len(mu_shared_int) == nW, 'paired window dim mismatch')
    neg_mu = [-int(v) for v in mu_shared_int]
    sc_pos, dp_pos = exact_window_dp(g, a, b, patterns, 1, lam_pos_int, mu_shared_int, scale)
    sc_neg, dp_neg = exact_window_dp(g, a, b, patterns, -1, lam_neg_int, neg_mu, scale)
    require(sc_pos.keys() == weights.keys() and sc_neg.keys() == weights.keys(), 'OD mismatch in paired window cert')
    pos_links = np.flatnonzero(x_int > 0)
    num_pos = (sum(int(x_int[e]) * int(lam_pos_int[e]) for e in pos_links)
               + sum(int(weights[ij]) * int(sc_pos[ij]) for ij in weights))
    num_neg = (sum(int(x_int[e]) * int(lam_neg_int[e]) for e in pos_links)
               + sum(int(weights[ij]) * int(sc_neg[ij]) for ij in weights))
    raw = Fraction(100 * (num_pos + num_neg), int(scale) * int(Q))
    require(raw >= 0, f'negative certified paired-window dual bound: {raw}')
    upper = min(Fraction(100), raw)
    status = 'exact_zero' if upper == 0 else ('certified_below_threshold' if upper < threshold else 'not_resolved_at_threshold')
    return dict(upper=rat(upper), unclipped_upper=rat(raw), conclusion=status,
                pos_num=str(num_pos), neg_num=str(num_neg), dp_pos=dp_pos, dp_neg=dp_neg)


def _audit_lp_primal(A, b_eq, x_sol):
    """Explicit LP primal residual audit (fixes Stage 9B-1 Audit Finding 5)."""
    if x_sol is None or not np.all(np.isfinite(x_sol)):
        return False, float('inf'), float('inf')
    denom = max(1.0, float(np.max(np.abs(b_eq))))
    eq_res = float(np.max(np.abs(A @ x_sol - b_eq))) / denom
    neg_res = float(max(0.0, -np.min(x_sol)))
    return bool(eq_res <= 1e-6 and neg_res <= 1e-7), eq_res, neg_res


def solve_and_certify_anon_turn(n, g, x_int, anon_turns, weights, Q, a, b, threshold, time_limit=60.0):
    w0 = time.perf_counter(); c0 = time.process_time()
    pos_links = np.flatnonzero(x_int > 0)
    link_row = {int(e): idx for idx, e in enumerate(pos_links)}
    turn_keys = sorted(anon_turns.keys())
    turn_row = {t: len(pos_links) + idx for idx, t in enumerate(turn_keys)}
    anon_set = set(turn_keys)
    nL = len(pos_links); nT = len(turn_keys)
    unit_scale = float(Q) / 10000.0
    rhs = [float(x_int[e]) / unit_scale for e in pos_links] + [float(anon_turns[t]) / unit_scale for t in turn_keys]
    next_row = nL + nT

    rows = []; cols = []; vals = []; score = []
    n_vars = 0
    for i, origin, terms, order, adj, _ in g.groups['full']:
        o_edges = {e for lst in adj.values() for e, _ in lst}
        can_co = (a in o_edges) and (b in o_edges)
        o_dem = sum(weights[(i, t)] for t in terms)
        o_dem_s = float(o_dem) / unit_scale
        state_row = {}; reach = {origin: {(-1, 0)}}
        for u in order:
            ss = reach.get(u)
            if not ss: continue
            for pe, bm in sorted(ss):
                state_row[(u, pe, bm)] = next_row; next_row += 1
                rhs.append(o_dem_s if (u == origin and pe == -1 and bm == 0) else 0.0)
            for e, v in adj.get(u, ()):
                eb = ((1 if e == a else 0) | (2 if e == b else 0)) if can_co else 0
                ns_set = reach.setdefault(v, set())
                for pe, bm in ss:
                    if pe >= 0 and (pe, e) not in anon_set: continue
                    ns_set.add((e, bm | eb))
        od_row = {}
        for u in sorted(terms):
            od_row[u] = next_row; next_row += 1
            rhs.append(float(weights[(i, u)]) / unit_scale)
        for u in order:
            ss = reach.get(u)
            if not ss: continue
            for pe, bm in sorted(ss):
                ru = state_row[(u, pe, bm)]
                if u in terms:
                    vid = n_vars; n_vars += 1
                    rows.extend([ru, od_row[u]]); cols.extend([vid, vid]); vals.extend([1.0, 1.0])
                    score.append(1.0 if (can_co and bm == 3) else 0.0)
                for e, v in adj.get(u, ()):
                    if pe >= 0 and (pe, e) not in anon_set: continue
                    eb = ((1 if e == a else 0) | (2 if e == b else 0)) if can_co else 0
                    rv = state_row[(v, e, bm | eb)]
                    vid = n_vars; n_vars += 1
                    rows.extend([ru, rv, link_row[e]]); cols.extend([vid, vid, vid]); vals.extend([1.0, -1.0, 1.0])
                    if pe >= 0:
                        rows.append(turn_row[(pe, e)]); cols.append(vid); vals.append(1.0)
                    score.append(0.0)

    A = coo_matrix((vals, (rows, cols)), shape=(next_row, n_vars)).tocsr()
    b_eq = np.array(rhs, dtype=float); c_sc = np.array(score, dtype=float)
    build_s = time.perf_counter() - w0

    t_lp0 = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', OptimizeWarning)
        r_min = linprog(c_sc, A_eq=A, b_eq=b_eq, bounds=(0.0, None), method='highs',
                        options={'time_limit': time_limit, 'threads': 1,
                                 'primal_feasibility_tolerance': 1e-9, 'dual_feasibility_tolerance': 1e-9})
        r_max = linprog(-c_sc, A_eq=A, b_eq=b_eq, bounds=(0.0, None), method='highs',
                        options={'time_limit': time_limit, 'threads': 1,
                                 'primal_feasibility_tolerance': 1e-9, 'dual_feasibility_tolerance': 1e-9})
    lp_s = time.perf_counter() - t_lp0

    if not (r_min.success and r_max.success):
        return dict(
            status='lp_unresolved_or_timeout', lp_lo_pp=None, lp_hi_pp=None, lp_width_pp=None,
            cert_upper_pp=rat(Fraction(100)), conclusion='not_resolved_at_threshold',
            rows=next_row, vars=n_vars, nnz=int(A.nnz),
            build_s=round(build_s, 4), lp_s=round(lp_s, 4), cert_dp_s=0.0,
            wall_s=round(time.perf_counter() - w0, 4), cpu_s=round(time.process_time() - c0, 4),
            min_status=int(r_min.status), max_status=int(r_max.status), inherited_from='none',
        ), None

    ok_min, eq_min, neg_min = _audit_lp_primal(A, b_eq, r_min.x)
    ok_max, eq_max, neg_max = _audit_lp_primal(A, b_eq, r_max.x)
    if not (ok_min and ok_max):
        return dict(
            status='lp_audit_failed', lp_lo_pp=None, lp_hi_pp=None, lp_width_pp=None,
            cert_upper_pp=rat(Fraction(100)), conclusion='not_resolved_at_threshold',
            primal_eq_res=max(eq_min, eq_max), primal_neg_res=max(neg_min, neg_max),
            rows=next_row, vars=n_vars, nnz=int(A.nnz),
            build_s=round(build_s, 4), lp_s=round(lp_s, 4), cert_dp_s=0.0,
            wall_s=round(time.perf_counter() - w0, 4), cpu_s=round(time.process_time() - c0, 4),
            inherited_from='none',
        ), None

    t_c0 = time.perf_counter()
    best_cert = None; best_art = None
    ym_max = r_max.eqlin.marginals; ym_min = r_min.eqlin.marginals
    for mult in (-1.0, 1.0):
        lam_max = [0] * n.m; lam_min = [0] * n.m
        for idx, e in enumerate(pos_links):
            lam_max[int(e)] = int(round(mult * float(ym_max[idx]) * CERT_SCALE))
            lam_min[int(e)] = int(round(mult * float(ym_min[idx]) * CERT_SCALE))
        tm_max = {turn_keys[j]: int(round(mult * float(ym_max[nL + j]) * CERT_SCALE))
                  for j in range(nT) if int(round(mult * float(ym_max[nL + j]) * CERT_SCALE)) != 0}
        tm_min = {turn_keys[j]: int(round(mult * float(ym_min[nL + j]) * CERT_SCALE))
                  for j in range(nT) if int(round(mult * float(ym_min[nL + j]) * CERT_SCALE)) != 0}
        chk = certify_anon_turn_dual(g, x_int, anon_turns, weights, Q, a, b, lam_max, lam_min, tm_max, tm_min, CERT_SCALE, threshold)
        if best_cert is None or unrat(chk['upper']) < unrat(best_cert['upper']):
            best_cert = chk
            best_art = dict(
                lam_max_int=lam_max, lam_min_int=lam_min,
                tau_max=[[e1, e2, v] for (e1, e2), v in sorted(tm_max.items())],
                tau_min=[[e1, e2, v] for (e1, e2), v in sorted(tm_min.items())],
                scale=CERT_SCALE,
            )
    cert_dp_s = time.perf_counter() - t_c0
    lo_pp = float(r_min.fun) * 100.0 / 10000.0
    hi_pp = float(-r_max.fun) * 100.0 / 10000.0
    lp_w = max(0.0, hi_pp - lo_pp)
    return dict(
        status='optimal', lp_lo_pp=lo_pp, lp_hi_pp=hi_pp, lp_width_pp=lp_w,
        cert_upper_pp=best_cert['upper'], conclusion=best_cert['conclusion'],
        excess_pp=max(0.0, float(unrat(best_cert['upper'])) - lp_w),
        primal_eq_res=max(eq_min, eq_max), primal_neg_res=max(neg_min, neg_max),
        rows=next_row, vars=n_vars, nnz=int(A.nnz),
        build_s=round(build_s, 4), lp_s=round(lp_s, 4), cert_dp_s=round(cert_dp_s, 4),
        wall_s=round(time.perf_counter() - w0, 4), cpu_s=round(time.process_time() - c0, 4),
        inherited_from='none',
    ), best_art


def _build_single_world_product_matrix(g, x_int, weights, Q, a, b, patterns, m_counts):
    mac = MultiAutomaton(patterns) if patterns else None
    win_edges = {e for pat in patterns for e in pat}
    pos_links = np.flatnonzero(x_int > 0)
    link_row = {int(e): idx for idx, e in enumerate(pos_links)}
    nL = len(pos_links); nW = len(patterns)
    unit_scale = float(Q) / 10000.0
    rhs = [float(x_int[e]) / unit_scale for e in pos_links] + [float(m_counts[j]) / unit_scale for j in range(nW)]
    next_row = nL + nW
    rows = []; cols = []; vals = []; score = []
    n_vars = 0

    for i, origin, terms, order, adj, _ in g.groups['full']:
        o_edges = {e for lst in adj.values() for e, _ in lst}
        can_co = (a in o_edges) and (b in o_edges)
        can_w = bool(mac is not None and (o_edges & win_edges))
        o_dem = sum(weights[(i, t)] for t in terms)
        o_dem_s = float(o_dem) / unit_scale
        if not can_co and not can_w:
            node_row = {}; reach = {origin}
            for u in order:
                if u in reach:
                    node_row[u] = next_row; next_row += 1
                    bal = o_dem_s if u == origin else 0.0
                    if u in terms: bal -= float(weights[(i, u)]) / unit_scale
                    rhs.append(bal)
                    for e, v in adj.get(u, ()): reach.add(v)
            for u in order:
                if u not in node_row: continue
                ru = node_row[u]
                for e, v in adj.get(u, ()):
                    rv = node_row[v]; vid = n_vars; n_vars += 1
                    rows.extend([ru, rv, link_row[e]]); cols.extend([vid, vid, vid]); vals.extend([1.0, -1.0, 1.0])
                    score.append(0.0)
        else:
            state_row = {}; reach = {origin: {(0, 0)}}
            for u in order:
                ss = reach.get(u)
                if not ss: continue
                for s, bm in sorted(ss):
                    state_row[(u, s, bm)] = next_row; next_row += 1
                    rhs.append(o_dem_s if (u == origin and s == 0 and bm == 0) else 0.0)
                for e, v in adj.get(u, ()):
                    eb = ((1 if e == a else 0) | (2 if e == b else 0)) if can_co else 0
                    ns_set = reach.setdefault(v, set())
                    for s, bm in ss:
                        ns, _ = mac.step(s, e) if can_w else (0, ())
                        ns_set.add((ns, bm | eb))
            od_row = {}
            for u in sorted(terms):
                od_row[u] = next_row; next_row += 1
                rhs.append(float(weights[(i, u)]) / unit_scale)
            for u in order:
                ss = reach.get(u)
                if not ss: continue
                for s, bm in sorted(ss):
                    ru = state_row[(u, s, bm)]
                    if u in terms:
                        vid = n_vars; n_vars += 1
                        rows.extend([ru, od_row[u]]); cols.extend([vid, vid]); vals.extend([1.0, 1.0])
                        score.append(1.0 if (can_co and bm == 3) else 0.0)
                    for e, v in adj.get(u, ()):
                        eb = ((1 if e == a else 0) | (2 if e == b else 0)) if can_co else 0
                        ns, hits = mac.step(s, e) if can_w else (0, ())
                        nb = bm | eb; rv = state_row[(v, ns, nb)]
                        vid = n_vars; n_vars += 1
                        rows.extend([ru, rv, link_row[e]]); cols.extend([vid, vid, vid]); vals.extend([1.0, -1.0, 1.0])
                        if hits:
                            for wi in hits: rows.append(nL + wi); cols.append(vid); vals.append(1.0)
                        score.append(0.0)
    A = coo_matrix((vals, (rows, cols)), shape=(next_row, n_vars)).tocsr()
    return A, np.array(rhs, dtype=float), np.array(score, dtype=float), nL, nW, pos_links


def solve_and_certify_fixed_window(n, g, x_int, weights, Q, a, b, patterns, m_counts, threshold, time_limit=60.0):
    w0 = time.perf_counter(); c0 = time.process_time()
    A, b_eq, c_sc, nL, nW, pos_links = _build_single_world_product_matrix(g, x_int, weights, Q, a, b, patterns, m_counts)
    build_s = time.perf_counter() - w0

    t_lp0 = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', OptimizeWarning)
        r_min = linprog(c_sc, A_eq=A, b_eq=b_eq, bounds=(0.0, None), method='highs',
                        options={'time_limit': time_limit, 'threads': 1,
                                 'primal_feasibility_tolerance': 1e-9, 'dual_feasibility_tolerance': 1e-9})
        r_max = linprog(-c_sc, A_eq=A, b_eq=b_eq, bounds=(0.0, None), method='highs',
                        options={'time_limit': time_limit, 'threads': 1,
                                 'primal_feasibility_tolerance': 1e-9, 'dual_feasibility_tolerance': 1e-9})
    lp_s = time.perf_counter() - t_lp0

    if not (r_min.success and r_max.success):
        return dict(
            status='lp_unresolved_or_timeout', K=nW, lp_lo_pp=None, lp_hi_pp=None, lp_width_pp=None,
            cert_upper_pp=rat(Fraction(100)), conclusion='not_resolved_at_threshold',
            rows=int(A.shape[0]), vars=int(A.shape[1]), nnz=int(A.nnz),
            build_s=round(build_s, 4), lp_s=round(lp_s, 4), cert_dp_s=0.0,
            wall_s=round(time.perf_counter() - w0, 4), cpu_s=round(time.process_time() - c0, 4),
            min_status=int(r_min.status), max_status=int(r_max.status), inherited_from='none',
        ), None

    ok_min, eq_min, neg_min = _audit_lp_primal(A, b_eq, r_min.x)
    ok_max, eq_max, neg_max = _audit_lp_primal(A, b_eq, r_max.x)
    if not (ok_min and ok_max):
        return dict(
            status='lp_audit_failed', K=nW, lp_lo_pp=None, lp_hi_pp=None, lp_width_pp=None,
            cert_upper_pp=rat(Fraction(100)), conclusion='not_resolved_at_threshold',
            primal_eq_res=max(eq_min, eq_max), primal_neg_res=max(neg_min, neg_max),
            rows=int(A.shape[0]), vars=int(A.shape[1]), nnz=int(A.nnz),
            build_s=round(build_s, 4), lp_s=round(lp_s, 4), cert_dp_s=0.0,
            wall_s=round(time.perf_counter() - w0, 4), cpu_s=round(time.process_time() - c0, 4),
            inherited_from='none',
        ), None

    t_c0 = time.perf_counter()
    best_cert = None; best_art = None
    ym_max = r_max.eqlin.marginals; ym_min = r_min.eqlin.marginals
    for mult in (-1.0, 1.0):
        lam_max = [0] * n.m; lam_min = [0] * n.m
        for idx, e in enumerate(pos_links):
            lam_max[int(e)] = int(round(mult * float(ym_max[idx]) * CERT_SCALE))
            lam_min[int(e)] = int(round(mult * float(ym_min[idx]) * CERT_SCALE))
        mu_max = [int(round(mult * float(ym_max[nL + j]) * CERT_SCALE)) for j in range(nW)]
        mu_min = [int(round(mult * float(ym_min[nL + j]) * CERT_SCALE)) for j in range(nW)]
        chk = certify_fixed_window_dual(g, x_int, weights, Q, a, b, patterns, m_counts,
                                        lam_max, mu_max, lam_min, mu_min, CERT_SCALE, threshold)
        if best_cert is None or unrat(chk['upper']) < unrat(best_cert['upper']):
            best_cert = chk
            best_art = dict(
                patterns=[list(p) for p in patterns],
                lam_max_int=lam_max, mu_max_int=mu_max,
                lam_min_int=lam_min, mu_min_int=mu_min, scale=CERT_SCALE,
            )
    cert_dp_s = time.perf_counter() - t_c0
    lo_pp = float(r_min.fun) * 100.0 / 10000.0
    hi_pp = float(-r_max.fun) * 100.0 / 10000.0
    lp_w = max(0.0, hi_pp - lo_pp)
    return dict(
        status='optimal', K=nW, lp_lo_pp=lo_pp, lp_hi_pp=hi_pp, lp_width_pp=lp_w,
        cert_upper_pp=best_cert['upper'], conclusion=best_cert['conclusion'],
        excess_pp=max(0.0, float(unrat(best_cert['upper'])) - lp_w),
        primal_eq_res=max(eq_min, eq_max), primal_neg_res=max(neg_min, neg_max),
        rows=int(A.shape[0]), vars=int(A.shape[1]), nnz=int(A.nnz),
        build_s=round(build_s, 4), lp_s=round(lp_s, 4), cert_dp_s=round(cert_dp_s, 4),
        wall_s=round(time.perf_counter() - w0, 4), cpu_s=round(time.process_time() - c0, 4),
        inherited_from='none',
    ), best_art


def solve_and_certify_paired_window(n, g, x_int, weights, Q, a, b, patterns, threshold, time_limit=90.0):
    w0 = time.perf_counter(); c0 = time.process_time()
    nW = len(patterns)
    A1, b1, sc1, nL, _, pos_links = _build_single_world_product_matrix(g, x_int, weights, Q, a, b, patterns, [0] * nW)
    base_idx = np.r_[np.arange(nL), np.arange(nL + nW, A1.shape[0])]
    A_base = A1[base_idx, :].tocoo()
    M_win = A1[nL:nL + nW, :].tocoo()
    n_base = len(base_idx); n_v1 = A1.shape[1]

    rows = np.concatenate([A_base.row, A_base.row + n_base, M_win.row + 2 * n_base, M_win.row + 2 * n_base])
    cols = np.concatenate([A_base.col, A_base.col + n_v1, M_win.col, M_win.col + n_v1])
    vals = np.concatenate([A_base.data, A_base.data, M_win.data, -M_win.data])
    A_pair = coo_matrix((vals, (rows, cols)), shape=(2 * n_base + nW, 2 * n_v1)).tocsr()
    b_base = b1[base_idx]
    b_pair = np.concatenate([b_base, b_base, np.zeros(nW, dtype=float)])
    c_pair = np.concatenate([-sc1, sc1])
    build_s = time.perf_counter() - w0

    t_lp0 = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', OptimizeWarning)
        res = linprog(c_pair, A_eq=A_pair, b_eq=b_pair, bounds=(0.0, None), method='highs',
                      options={'time_limit': time_limit, 'threads': 1,
                               'primal_feasibility_tolerance': 1e-9, 'dual_feasibility_tolerance': 1e-9})
    lp_s = time.perf_counter() - t_lp0

    if not res.success:
        return dict(
            status='lp_unresolved_or_timeout', K=nW, lp_width_pp=None,
            cert_upper_pp=rat(Fraction(100)), conclusion='not_resolved_at_threshold',
            rows=int(A_pair.shape[0]), vars=int(A_pair.shape[1]), nnz=int(A_pair.nnz),
            build_s=round(build_s, 4), lp_s=round(lp_s, 4), cert_dp_s=0.0,
            wall_s=round(time.perf_counter() - w0, 4), cpu_s=round(time.process_time() - c0, 4),
            lp_status=int(res.status),
        ), None

    ok_p, eq_p, neg_p = _audit_lp_primal(A_pair, b_pair, res.x)
    if not ok_p:
        return dict(
            status='lp_audit_failed', K=nW, lp_width_pp=None,
            cert_upper_pp=rat(Fraction(100)), conclusion='not_resolved_at_threshold',
            primal_eq_res=eq_p, primal_neg_res=neg_p,
            rows=int(A_pair.shape[0]), vars=int(A_pair.shape[1]), nnz=int(A_pair.nnz),
            build_s=round(build_s, 4), lp_s=round(lp_s, 4), cert_dp_s=0.0,
            wall_s=round(time.perf_counter() - w0, 4), cpu_s=round(time.process_time() - c0, 4),
        ), None

    t_c0 = time.perf_counter()
    ym = res.eqlin.marginals
    best_cert = None; best_art = None
    for mult in (-1.0, 1.0):
        lam_pos = [0] * n.m; lam_neg = [0] * n.m
        for idx, e in enumerate(pos_links):
            lam_pos[int(e)] = int(round(mult * float(ym[idx]) * CERT_SCALE))
            lam_neg[int(e)] = int(round(mult * float(ym[n_base + idx]) * CERT_SCALE))
        mu_sh = [int(round(mult * float(ym[2 * n_base + j]) * CERT_SCALE)) for j in range(nW)]
        chk = certify_paired_window_dual(g, x_int, weights, Q, a, b, patterns, lam_pos, lam_neg, mu_sh, CERT_SCALE, threshold)
        if best_cert is None or unrat(chk['upper']) < unrat(best_cert['upper']):
            best_cert = chk
            best_art = dict(
                patterns=[list(p) for p in patterns],
                lam_pos_int=lam_pos, lam_neg_int=lam_neg, mu_shared_int=mu_sh, scale=CERT_SCALE,
            )
    cert_dp_s = time.perf_counter() - t_c0
    lp_w = max(0.0, float(-res.fun) * 100.0 / 10000.0)
    return dict(
        status='optimal', K=nW, lp_width_pp=lp_w,
        cert_upper_pp=best_cert['upper'], conclusion=best_cert['conclusion'],
        excess_pp=max(0.0, float(unrat(best_cert['upper'])) - lp_w),
        primal_eq_res=eq_p, primal_neg_res=neg_p,
        rows=int(A_pair.shape[0]), vars=int(A_pair.shape[1]), nnz=int(A_pair.nnz),
        build_s=round(build_s, 4), lp_s=round(lp_s, 4), cert_dp_s=round(cert_dp_s, 4),
        wall_s=round(time.perf_counter() - w0, 4), cpu_s=round(time.process_time() - c0, 4),
    ), best_art


def run_lp_free_window_bundle_v2(g, x_int, c_price, weights, Q, a, b, patterns, m_counts, r_ref,
                                 od_bundle_res, od_bundle_art, threshold, max_iters=60):
    """Monotonic warm-started LP-free Fixed Bundle on Fixed-Value Anonymous Windows
    (fixes Stage 9B-1 Audit Finding 3: inherits od_bundle duals & guarantees bundle16 <= od_bundle)."""
    w0 = time.perf_counter(); c0 = time.process_time()
    mac = MultiAutomaton(patterns)
    win_edges = {e for pat in patterns for e in pat}
    pos_links = np.flatnonzero(x_int > 0)
    nL = len(pos_links); nW = len(patterns)
    b_full = x_int.astype(float) / Q
    m_full = np.array([c / Q for c in m_counts], dtype=float)
    od_cap = unrat(od_bundle_res['upper'])
    od_lam_max = np.array(od_bundle_art['lam_max_int'], dtype=float) / od_bundle_art['scale']
    od_lam_min = np.array(od_bundle_art['lam_min_int'], dtype=float) / od_bundle_art['scale']

    def eval_oracle(sign, lam, mu):
        st_pen = [-sum(mu[idx] for idx in hs) if hs else 0.0 for hs in mac.hits]
        e_cost = [-float(lam[e]) for e in range(g.n.m)]
        flow_e = np.zeros(g.n.m, dtype=float)
        flow_w = np.zeros(nW, dtype=float)
        val_sum = 0.0
        r_term = float(sign)
        for i, origin, terms, order, adj, _ in g.groups['full']:
            o_edges = {e for lst in adj.values() for e, _ in lst}
            can_co = (a in o_edges) and (b in o_edges)
            can_w = bool(o_edges & win_edges)
            if not can_co and not can_w:
                dist = {origin: 0.0}; bp = {}
                for u in order:
                    val = dist.pop(u, None)
                    if val is None: continue
                    if u in terms: val_sum += (weights[(i, u)] / Q) * val
                    for e, v in adj.get(u, ()):
                        cand = val + e_cost[e]
                        if v not in dist or cand > dist[v]:
                            dist[v] = cand; bp[v] = (u, e)
                mass = {u: weights[(i, u)] / Q for u in terms}
                for u in reversed(order):
                    mu_u = mass.get(u, 0.0)
                    if mu_u and u in bp:
                        pu, e = bp[u]; flow_e[e] += mu_u
                        mass[pu] = mass.get(pu, 0.0) + mu_u
            else:
                layers = {origin: {(0, 0): (0.0, None)}}
                bp = {}; scores = {}
                for u in order:
                    layer = layers.pop(u, None)
                    if not layer: continue
                    for (st, bits), (val, parent) in layer.items():
                        if parent is not None: bp[(u, st, bits)] = parent
                        if u in terms:
                            key = (i, u)
                            tot = val + (r_term if (can_co and bits == 3) else 0.0)
                            if key not in scores or tot > scores[key][0]:
                                scores[key] = (tot, (u, st, bits))
                        for e, v in adj.get(u, ()):
                            nxt = mac.step(st, e)[0] if can_w else 0
                            nb = (bits | (1 if e == a else 0) | (2 if e == b else 0)) if can_co else 0
                            cand = val + e_cost[e] + (st_pen[nxt] if can_w else 0.0)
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
                        flow_e[e] += w_od
                        if can_w:
                            hs = mac.hits[cur[1]]
                            if hs:
                                for idx in hs: flow_w[idx] += w_od
                        cur = (pu, ps, pm)
        return float(np.dot(b_full, lam)) + float(np.dot(m_full, mu)) + val_sum, b_full - flow_e, m_full - flow_w

    best_lam = {}; best_mu = {}
    for side, sign, warm_l in (('max', 1, od_lam_max), ('min', -1, od_lam_min)):
        lam_fp = np.zeros(g.n.m, dtype=float)
        if sign == 1: lam_fp[a if x_int[a] <= x_int[b] else b] = 1.0
        lam_fp += (10240.0 / D) * np.array(c_price, dtype=float)
        mu0 = np.zeros(nW, dtype=float)
        # Choose strictly tighter warm start between inherited od_bundle dual and Frechet+price
        cands = []
        for l0 in (warm_l, lam_fp):
            fv, gl, gm = eval_oracle(sign, l0, mu0)
            cands.append((fv, l0, gl, gm))
        f0, lam0, gl0, gm0 = min(cands, key=lambda t: t[0])
        side_lb = r_ref if sign == 1 else -r_ref
        if od_cap <= Fraction(1, 10**7) or f0 <= side_lb + 1e-11:
            best_lam[side] = lam0; best_mu[side] = mu0
            continue
        v0 = np.concatenate([lam0[pos_links], mu0])
        g0 = np.concatenate([gl0[pos_links], gm0])
        def eval_fn(v):
            lf = np.zeros(g.n.m); lf[pos_links] = v[:nL]
            fv, gl, gm = eval_oracle(sign, lf, v[nL:])
            return fv, np.concatenate([gl[pos_links], gm])
        vb, _, _, _, _ = _kiwiel_bundle_loop(eval_fn, v0, f0, g0, 1, max_iters=max_iters)
        lf = np.zeros(g.n.m); lf[pos_links] = vb[:nL]
        best_lam[side] = lf; best_mu[side] = vb[nL:]

    lam_max_int = [int(round(v * CERT_SCALE)) for v in best_lam['max']]
    lam_min_int = [int(round(v * CERT_SCALE)) for v in best_lam['min']]
    mu_max_int = [int(round(v * CERT_SCALE)) for v in best_mu['max']]
    mu_min_int = [int(round(v * CERT_SCALE)) for v in best_mu['min']]
    cert = certify_fixed_window_dual(g, x_int, weights, Q, a, b, patterns, m_counts,
                                     lam_max_int, mu_max_int, lam_min_int, mu_min_int, CERT_SCALE, threshold)
    used_fb = False
    raw_u = cert['upper']
    if unrat(cert['upper']) > od_cap:
        # Monotonic fallback: inherit od_bundle exact integer duals with mu=0
        used_fb = True
        lam_max_int = list(od_bundle_art['lam_max_int'])
        lam_min_int = list(od_bundle_art['lam_min_int'])
        mu_max_int = [0] * nW
        mu_min_int = [0] * nW
        cert = certify_fixed_window_dual(g, x_int, weights, Q, a, b, patterns, m_counts,
                                         lam_max_int, mu_max_int, lam_min_int, mu_min_int, od_bundle_art['scale'], threshold)
        sc_used = od_bundle_art['scale']
    else:
        sc_used = CERT_SCALE

    return dict(
        K=nW, cert_upper_pp=cert['upper'], raw_bundle_upper_pp=raw_u,
        used_fallback=used_fb, conclusion=cert['conclusion'],
        wall_s=round(time.perf_counter() - w0, 4), cpu_s=round(time.process_time() - c0, 4),
    ), dict(patterns=[list(p) for p in patterns], lam_max_int=lam_max_int, mu_max_int=mu_max_int,
            lam_min_int=lam_min_int, mu_min_int=mu_min_int, scale=sc_used, used_fallback=used_fb)


def wilson_ci95(k, n):
    """Exact Wilson score 95% confidence interval for binomial proportion k/n."""
    if n <= 0:
        return (0.0, 0.0)
    z = 1.959963984540054
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def get_rss_mb():
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)
