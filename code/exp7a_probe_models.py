#!/usr/bin/env python3
"""15-second probe comparing P_obs LP, active-network outer LP, and Turn-Markov on 6 diverse InTAS pairs."""
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_k] = "1"

import gzip, json, math, time
from collections import Counter, defaultdict, deque
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix, csr_matrix, eye
from scipy.sparse.linalg import spsolve

t0 = time.perf_counter()
data_path = Path("/mnt/New_research1/PathRisk/pathrisk_stage9d/outputs/exp7_intas/clean_trips_full.json.gz")
with gzip.open(data_path, "rt", encoding="utf-8") as f:
    D = json.load(f)

macro_edges, trips, jxy = D["macro_edges"], D["trips"], D["junction_xy"]

# Turn-level lossless contraction (identical to exp7a_diag.py)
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
uniq_routes = list(Counter(tuple(s) for s in ctrips).items())  # [(route_tuple, true_count)]
R = len(uniq_routes)
link_cnt = Counter(e for s in ctrips for e in s)
turn_cnt = Counter((a, b) for s in ctrips for a, b in zip(s, s[1:]))
start_cnt = Counter(s[0] for s in ctrips)

# Absorbing Turn-Markov transition matrix P[e1, e2] = t(e1,e2)/x(e1)
pr, pc, pv = [], [], []
for (e1, e2), c in turn_cnt.items():
    pr.append(e1); pc.append(e2); pv.append(c / link_cnt[e1])
P_mat = csr_matrix((pv, (pr, pc)), shape=(M, M))
start_vec = np.zeros(M)
for e, c in start_cnt.items():
    start_vec[e] = c

def turn_markov_coexp_pp(a: int, b: int) -> float:
    def hit_prob(target: int):
        A = (eye(M, format="csc") - P_mat.tocsc()).tolil()
        A.rows[target] = [target]; A.data[target] = [1.0]
        rhs = np.zeros(M); rhs[target] = 1.0
        return spsolve(A.tocsc(), rhs)
    qb = hit_prob(b)
    qa = hit_prob(a)
    A = (eye(M, format="csc") - P_mat.tocsc()).tolil()
    A.rows[a] = [a]; A.data[a] = [1.0]
    A.rows[b] = [b]; A.data[b] = [1.0]
    rhs = np.zeros(M); rhs[a] = qb[a]; rhs[b] = qa[b]
    qab = spsolve(A.tocsc(), rhs)
    return 100.0 * float(np.dot(start_vec, qab)) / Q

# Pick 6 diverse non-adjacent pairs (2 Near, 2 Mid, 2 Far) with flow>=200 & co-exposure in [50, 0.85*min(xa,xb)]
adj = defaultdict(list)
for c in corridors:
    adj[c["u"]].append((c["v"], c["id"]))

def edge_hop(a, b):
    best = 999
    for s_e, d_e in ((a, b), (b, a)):
        st, tg = corridors[s_e]["v"], corridors[d_e]["u"]
        if st == tg: return 1
        q, seen = deque([(st, 1)]), {st}
        while q:
            u, d = q.popleft()
            if d >= best or d >= 15: continue
            for v, _ in adj[u]:
                if v == tg: best = min(best, d + 1); break
                if v not in seen: seen.add(v); q.append((v, d + 1))
    return best

hi_set = {e for e, c in link_cnt.items() if c >= 200}
co_cnt = Counter()
for r, cnt in uniq_routes:
    pres = [e for e in r if e in hi_set]
    for i in range(len(pres)):
        for j in range(i + 1, len(pres)):
            a, b = (pres[i], pres[j]) if pres[i] < pres[j] else (pres[j], pres[i])
            co_cnt[(a, b)] += cnt

picked = {"Near_2_3": [], "Mid_4_6": [], "Far_ge7": []}
used_links = set()
for (a, b), cc in co_cnt.most_common():
    if all(len(v) >= 2 for v in picked.values()): break
    if a in used_links or b in used_links: continue
    if cc < 40 or cc > 0.85 * min(link_cnt[a], link_cnt[b]): continue
    h = edge_hop(a, b)
    if h < 2: continue
    st = "Near_2_3" if h <= 3 else ("Mid_4_6" if h <= 6 else "Far_ge7")
    if len(picked[st]) < 2:
        picked[st].append((a, b, h, cc))
        used_links.add(a); used_links.add(b)

probe_pairs = [(st, a, b, h, cc) for st in ("Near_2_3", "Mid_4_6", "Far_ge7") for (a, b, h, cc) in picked[st]]

# Test P_obs LP (OD_LINK and ANON_TURN) under TAZ 1000m and 1500m
for grid_m in (1000, 1500):
    def cell(jid):
        x, y = jxy[jid]
        return (int(math.floor(x / grid_m)), int(math.floor(y / grid_m)))

    od_idx = {}
    rows_od, cols_od, vals_od = [], [], []
    rhs_od = defaultdict(float)
    for j, (r, cnt) in enumerate(uniq_routes):
        od = (cell(corridors[r[0]]["u"]), cell(corridors[r[-1]]["v"]))
        if od not in od_idx: od_idx[od] = len(od_idx)
        rows_od.append(od_idx[od]); cols_od.append(j); vals_od.append(1.0)
        rhs_od[od_idx[od]] += cnt

    n_od = len(od_idx)
    rows_lk, cols_lk, vals_lk = [], [], []
    for j, (r, _cnt) in enumerate(uniq_routes):
        for e in r:
            rows_lk.append(n_od + e); cols_lk.append(j); vals_lk.append(1.0)
    b_odlk = np.zeros(n_od + M)
    for k, v in rhs_od.items(): b_odlk[k] = v
    for e, c in link_cnt.items(): b_odlk[n_od + e] = c
    A_odlk = coo_matrix((vals_od + vals_lk, (rows_od + rows_lk, cols_od + cols_lk)), shape=(n_od + M, R)).tocsr()

    turn_idx = {t: i for i, t in enumerate(sorted(turn_cnt))}
    n_t = len(turn_idx)
    rows_t, cols_t, vals_t = [], [], []
    for j, (r, _cnt) in enumerate(uniq_routes):
        for t in zip(r, r[1:]):
            rows_t.append(n_od + M + turn_idx[t]); cols_t.append(j); vals_t.append(1.0)
    b_turn = np.concatenate([b_odlk, np.array([turn_cnt[t] for t in sorted(turn_cnt)], dtype=float)])
    A_turn = coo_matrix((vals_od + vals_lk + vals_t, (rows_od + rows_lk + rows_t, cols_od + cols_lk + cols_t)), shape=(n_od + M + n_t, R)).tocsr()

    print(f"\n=== PROBE P_obs (R={R} routes) | TAZ={grid_m}m (ODs={n_od}) ===")
    for st, a, b, h, cc in probe_pairs:
        c_obj = np.array([1.0 if (a in r and b in r) else 0.0 for r, _ in uniq_routes])
        true_pp = 100.0 * cc / Q
        pa, pb = link_cnt[a] / Q, link_cnt[b] / Q
        fr_lo = 100.0 * max(0.0, pa + pb - 1.0)
        fr_hi = 100.0 * min(pa, pb)
        mk_pp = turn_markov_coexp_pp(a, b)

        ts = time.perf_counter()
        lo1 = linprog(c_obj, A_eq=A_odlk, b_eq=b_odlk, bounds=(0, None), method="highs").fun * 100.0 / Q
        hi1 = -linprog(-c_obj, A_eq=A_odlk, b_eq=b_odlk, bounds=(0, None), method="highs").fun * 100.0 / Q
        dt1 = time.perf_counter() - ts

        ts = time.perf_counter()
        lo2 = linprog(c_obj, A_eq=A_turn, b_eq=b_turn, bounds=(0, None), method="highs").fun * 100.0 / Q
        hi2 = -linprog(-c_obj, A_eq=A_turn, b_eq=b_turn, bounds=(0, None), method="highs").fun * 100.0 / Q
        dt2 = time.perf_counter() - ts

        print(
            f"  {st:8s} ({a:4d},{b:4d}) hop={h:2d} | true={true_pp:6.3f}% | Markov={mk_pp:6.3f}% (err={mk_pp-true_pp:+6.3f}) "
            f"| Fr=[{fr_lo:5.2f},{fr_hi:5.2f}] | Pobs_OD=[{lo1:6.3f},{hi1:6.3f}] (w={hi1-lo1:6.3f},{dt1:.2f}s) "
            f"| Pobs_TRN=[{lo2:6.3f},{hi2:6.3f}] (w={hi2-lo2:6.3f},{dt2:.2f}s)"
        )

print(f"\n[DONE] Probe finished in {time.perf_counter()-t0:.2f}s")