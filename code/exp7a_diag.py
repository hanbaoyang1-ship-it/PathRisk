#!/usr/bin/env python3
"""10-second diagnostic on clean_trips_full.json.gz before designing Exp 7B."""
import gzip, json, math, time
from collections import Counter, defaultdict, deque
from pathlib import Path

t0 = time.perf_counter()
data_path = Path("/mnt/New_research1/PathRisk/pathrisk_stage9d/outputs/exp7_intas/clean_trips_full.json.gz")
with gzip.open(data_path, "rt", encoding="utf-8") as f:
    D = json.load(f)

macro_edges = D["macro_edges"]
trips = D["trips"]
jxy = D["junction_xy"]

# 1. Turn-level strictly lossless chain contraction (handles 2-way straight OSM segments)
out_t = defaultdict(set)
in_t = defaultdict(set)
starts, ends = set(), set()
for seq in trips:
    starts.add(seq[0])
    ends.add(seq[-1])
    for a, b in zip(seq, seq[1:]):
        out_t[a].add(b)
        in_t[b].add(a)

nxt_map, prv_map = {}, {}
for e1, outs in out_t.items():
    if len(outs) == 1:
        e2 = next(iter(outs))
        if e1 != e2 and len(in_t[e2]) == 1 and e1 not in ends and e2 not in starts:
            nxt_map[e1] = e2
            prv_map[e2] = e1

e2c = {}
corridors = []
active = sorted({e for s in trips for e in s})
for e in active:
    if e in prv_map:
        continue
    ch = [e]
    seen = {e}
    cur = e
    while cur in nxt_map and nxt_map[cur] not in seen:
        nx = nxt_map[cur]
        if macro_edges[ch[0]]["u"] == macro_edges[nx]["v"]:
            break
        ch.append(nx)
        seen.add(nx)
        cur = nx
    cid = len(corridors)
    corridors.append({
        "id": cid,
        "u": macro_edges[ch[0]]["u"],
        "v": macro_edges[ch[-1]]["v"],
        "length_m": round(sum(macro_edges[x]["length_m"] for x in ch), 2),
        "members": ch,
    })
    for x in ch:
        e2c[x] = cid

ctrips = []
for seq in trips:
    cseq, i = [], 0
    while i < len(seq):
        cid = e2c[seq[i]]
        mem = corridors[cid]["members"]
        assert seq[i:i + len(mem)] == mem
        cseq.append(cid)
        i += len(mem)
    assert len(set(cseq)) == len(cseq)
    ctrips.append(cseq)

lens = sorted(len(s) for s in ctrips)
link_cnt = Counter(e for s in ctrips for e in s)
turn_cnt = Counter((a, b) for s in ctrips for a, b in zip(s, s[1:]))
uniq_routes = Counter(tuple(s) for s in ctrips)
cnodes = {c["u"] for c in corridors} | {c["v"] for c in corridors}

print(f"=== TURN-LEVEL LOSSLESS CONTRACTION ({time.perf_counter()-t0:.2f}s) ===")
print(f"Trips={len(ctrips)} | Unique routes={len(uniq_routes)} | Nodes={len(cnodes)} | Arterial links={len(corridors)} | Turns={len(turn_cnt)}")
print(f"Trip arterial len: min={lens[0]}, p25={lens[len(lens)//4]}, med={lens[len(lens)//2]}, p75={lens[3*len(lens)//4]}, max={lens[-1]}")
print(f"Links >= 100 trips: {sum(c>=100 for c in link_cnt.values())} | >= 200: {sum(c>=200 for c in link_cnt.values())} | >= 300: {sum(c>=300 for c in link_cnt.values())}")

# 2. Check route diversity per TAZ-OD pair
for grid_m in (1000, 1500, 2000):
    def cell(jid):
        x, y = jxy[jid]
        return (int(math.floor(x / grid_m)), int(math.floor(y / grid_m)))
    od_routes = defaultdict(set)
    od_trips = Counter()
    for r, cnt in uniq_routes.items():
        od = (cell(corridors[r[0]]["u"]), cell(corridors[r[-1]]["v"]))
        od_routes[od].add(r)
        od_trips[od] += cnt
    multi_od = [od for od, rs in od_routes.items() if len(rs) >= 2]
    trips_in_multi = sum(od_trips[od] for od in multi_od)
    print(f"TAZ {grid_m:4d}m: ODs={len(od_trips):4d} | ODs w/ >=2 realized routes={len(multi_od):4d} | trips in multi-route ODs={trips_in_multi:5d} ({100*trips_in_multi/len(ctrips):.1f}%)")

# 3. Check candidate co-exposed non-adjacent high-flow arterial pairs (>= 200 trips each)
hi_links = sorted([e for e, c in link_cnt.items() if c >= 200], key=lambda e: -link_cnt[e])
adj = defaultdict(list)
for c in corridors:
    adj[c["u"]].append((c["v"], c["id"]))

# Co-exposure counts among hi_links
hi_set = set(hi_links)
co_cnt = Counter()
for r, cnt in uniq_routes.items():
    present = [e for e in r if e in hi_set]
    for i in range(len(present)):
        a = present[i]
        for j in range(i + 1, len(present)):
            b = present[j]
            key = (a, b) if a < b else (b, a)
            co_cnt[key] += cnt

# Compute undirected/directed hop distance between hi_links via BFS from v(a) to u(b)
def edge_hop(a, b):
    # min intermediate edges between a and b in either direction
    best = 999
    for src_e, dst_e in ((a, b), (b, a)):
        start = corridors[src_e]["v"]
        target = corridors[dst_e]["u"]
        if start == target:
            return 1
        q = deque([(start, 1)])
        seen = {start}
        while q:
            u, d = q.popleft()
            if d >= best or d >= 15:
                continue
            for v, _eid in adj[u]:
                if v == target:
                    best = min(best, d + 1)
                    break
                if v not in seen:
                    seen.add(v)
                    q.append((v, d + 1))
    return best

strata = Counter()
samples = defaultdict(list)
for (a, b), cc in co_cnt.most_common(400):
    if cc < 20:
        continue
    h = edge_hop(a, b)
    if h < 2:
        continue
    st = "Near_2_3" if h <= 3 else ("Mid_4_6" if h <= 6 else "Far_ge7")
    strata[st] += 1
    if len(samples[st]) < 3:
        samples[st].append((a, b, link_cnt[a], link_cnt[b], cc, h))

print("=== CANDIDATE PAIRS (both >= 200 trips, co-exposure >= 20, hop >= 2, top 400 checked) ===")
print("Strata counts:", dict(strata))
for st in ("Near_2_3", "Mid_4_6", "Far_ge7"):
    print(f"  {st}: {samples[st]}")