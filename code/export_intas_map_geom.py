#!/usr/bin/env python3
"""Export lightweight Ingolstadt road geometry + peak flows for Figure 7(a)."""
import gzip, json, time, xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

t0 = time.perf_counter()
out_dir = Path("/mnt/New_research1/PathRisk/pathrisk_stage9d/outputs/exp7_intas")
net_xml = Path("/mnt/New_research1/Dataset/InTAS-master/scenario/ingolstadt.net.xml")

with gzip.open(out_dir / "clean_trips_full.json.gz", "rt", encoding="utf-8") as f:
    D = json.load(f)
macro_edges, trips, jxy = D["macro_edges"], D["trips"], D["junction_xy"]

raw_shapes, bg_segments = {}, []
for _, elem in ET.iterparse(str(net_xml), events=("end",)):
    if elem.tag == "edge" and elem.attrib.get("function") != "internal":
        eid = elem.attrib["id"]
        lanes = elem.findall("lane")
        if lanes and "shape" in lanes[0].attrib:
            pts = [[round(float(x), 1) for x in pt.split(",")] for pt in lanes[0].attrib["shape"].split()]
            raw_shapes[eid] = pts
            bg_segments.append([pts[0], pts[-1]])
        elem.clear()

out_t, in_t, starts, ends = defaultdict(set), defaultdict(set), set(), set()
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
    pts = []
    for me in ch:
        for reid in macro_edges[me]["raw_edges"]:
            sp = raw_shapes.get(reid, [])
            if sp:
                pts.extend(sp if not pts else sp[1:])
    if not pts:
        u0, v1 = macro_edges[ch[0]]["u"], macro_edges[ch[-1]]["v"]
        if u0 in jxy and v1 in jxy:
            pts = [[round(jxy[u0][0], 1), round(jxy[u0][1], 1)], [round(jxy[v1][0], 1), round(jxy[v1][1], 1)]]
    if len(pts) > 12:
        step = max(1, (len(pts) - 2) // 10)
        pts = [pts[0]] + pts[1:-1:step] + [pts[-1]]
    corridors.append({"id": cid, "n_mem": len(ch), "pts": pts})
    for x in ch:
        e2c[x] = cid

ctrips = []
for seq in trips:
    cseq, i = [], 0
    while i < len(seq):
        cid = e2c[seq[i]]; cseq.append(cid); i += corridors[cid]["n_mem"]
    ctrips.append(cseq)

link_cnt = Counter(e for s in ctrips for e in s)
showcase = {}
for tag, a, b in [("intas_24", 1769, 4223), ("intas_27", 3665, 3893), ("intas_16", 113, 4305)]:
    co_e = Counter(e for s in ctrips if (a in s and b in s) for e in s)
    showcase[tag] = {"a": a, "b": b, "co_links": {str(k): v for k, v in co_e.items() if v >= 10}}

out_gz = out_dir / "intas_map_geom.json.gz"
with gzip.open(out_gz, "wt", encoding="utf-8") as gz:
    json.dump({
        "bg_segments": bg_segments,
        "corridors": [{"id": c["id"], "flow": link_cnt[c["id"]], "pts": c["pts"]} for c in corridors],
        "showcase": showcase,
    }, gz, separators=(",", ":"))
print(f"Done in {time.perf_counter()-t0:.2f}s | size={out_gz.stat().st_size/1024:.1f} KB | saved: {out_gz}")