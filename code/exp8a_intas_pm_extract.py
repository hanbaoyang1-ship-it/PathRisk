#!/usr/bin/env python3
"""
Exp 8A (Option B - Step 1): InTAS SUMO Evening-Peak (16:30-17:30) trajectory export,
automatic route-shard discovery, simple-path audit, 100%-lossless degree-2 junction
contraction, and multi-scale TAZ diagnostics.

Time windows (exact 85-min symmetric mirror of Morning Peak 06:50-08:15):
  - full : SUMO [58800, 63900] (16:20-17:45: 10m warm-up + 60m cohort + 15m clearance),
           cohort depart in [59400, 63000) (16:30-17:30) & arrival <= 63900 (17:45).
  - smoke: SUMO [60900, 61500] (16:55-17:05: 10m slice across the 17:00 peak),
           cohort depart in [60900, 61500) & arrival <= 61500.
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import subprocess
import time
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path


def discover_route_files(scen_dir: Path, sim_begin: float, sim_end: float) -> tuple[list[str], list[dict]]:
    """
    Automatically scan scenario route files (from InTAS.sumocfg / InTAS_buildings.sumocfg
    or routes/*.xml) and select all flow files plus all vehicle route shards whose
    departure times overlap [sim_begin - 900, sim_end].
    """
    candidates: list[str] = []
    for cfg_name in ("InTAS.sumocfg", "InTAS_buildings.sumocfg"):
        cfg_path = scen_dir / cfg_name
        if cfg_path.exists():
            root = ET.parse(str(cfg_path)).getroot()
            rf = root.find(".//route-files")
            if rf is not None and rf.attrib.get("value"):
                candidates = [x.strip() for x in rf.attrib["value"].split(",") if x.strip()]
                break

    if not candidates:
        rdir = scen_dir / "routes"
        if (rdir / "BusRoutes.flow.xml").exists():
            candidates.append("routes/BusRoutes.flow.xml")
        for p in sorted(rdir.glob("InTAS_*.rou.xml")):
            candidates.append(f"routes/{p.name}")

    selected: list[str] = []
    shard_meta: list[dict] = []
    for rel in candidates:
        fpath = scen_dir / rel
        if not fpath.exists() or "ped" in fpath.name.lower():
            continue
        n_veh = 0
        n_flow = 0
        min_dep = float("inf")
        max_dep = float("-inf")
        for _, elem in ET.iterparse(str(fpath), events=("end",)):
            if elem.tag in ("vehicle", "trip", "person", "personFlow"):
                if "depart" in elem.attrib:
                    try:
                        d = float(elem.attrib["depart"])
                        min_dep = min(min_dep, d)
                        max_dep = max(max_dep, d)
                        n_veh += 1
                    except ValueError:
                        pass
                elem.clear()
            elif elem.tag == "flow":
                b = float(elem.attrib.get("begin", "0"))
                e = float(elem.attrib.get("end", "86400"))
                min_dep = min(min_dep, b)
                max_dep = max(max_dep, e)
                n_flow += 1
                elem.clear()

        keep = False
        if n_flow > 0 and max_dep >= sim_begin and min_dep <= sim_end:
            keep = True
        elif n_veh > 0 and max_dep >= (sim_begin - 900.0) and min_dep <= sim_end:
            keep = True

        info = {
            "file": rel,
            "n_vehicles": n_veh,
            "n_flows": n_flow,
            "min_depart_s": None if min_dep == float("inf") else round(min_dep, 1),
            "max_depart_s": None if max_dep == float("-inf") else round(max_dep, 1),
            "selected": keep,
        }
        shard_meta.append(info)
        if keep:
            selected.append(rel)

    if not selected:
        raise RuntimeError(f"No route files overlapped [{sim_begin}, {sim_end}] in {scen_dir}")
    print(f"[ROUTES] Selected {len(selected)}/{len(shard_meta)} route files: {', '.join(selected)}", flush=True)
    return selected, shard_meta


def run_sumo(scen_dir: Path, out_xml: Path, route_files: list[str], begin: int, end: int, seed: int) -> float:
    cmd = [
        "sumo",
        "-n", "ingolstadt.net.xml",
        "-r", ",".join(route_files),
        "-a", "BusStations.add.xml",
        "--begin", str(begin),
        "--end", str(end),
        "--step-length", "0.1",
        "--route-steps", "200",
        "--ignore-junction-blocker", "15",
        "--time-to-teleport", "300",
        "--time-to-teleport.highways", "300",
        "--max-depart-delay", "300",
        "--device.rerouting.probability", "0.82",
        "--device.rerouting.period", "300",
        "--device.rerouting.synchronize",
        "--xml-validation", "never",
        "--no-step-log",
        "--no-warnings",
        "--vehroute-output", str(out_xml),
        "--vehroute-output.last-route",
        "--seed", str(seed),
    ]
    env = os.environ.copy()
    env.setdefault("SUMO_HOME", "/usr/share/sumo")
    print(f"[SUMO] window=[{begin}, {end}] ({(end-begin)/60:.1f} sim min) | out={out_xml}", flush=True)
    t0 = time.perf_counter()
    res = subprocess.run(cmd, cwd=str(scen_dir), env=env, capture_output=True, text=True)
    dt = time.perf_counter() - t0
    if res.returncode != 0:
        print(res.stdout[-1200:], flush=True)
        print(res.stderr[-1200:], flush=True)
        raise RuntimeError(f"SUMO exited with code {res.returncode}")
    print(f"[SUMO] Done in {dt:.1f}s ({out_xml.stat().st_size / 1e6:.2f} MB)", flush=True)
    return dt


def parse_net(net_xml: Path):
    edges = {}
    jxy = {}
    for _, elem in ET.iterparse(str(net_xml), events=("end",)):
        tag = elem.tag
        if tag == "edge":
            if elem.attrib.get("function") != "internal":
                eid = elem.attrib["id"]
                u, v = elem.attrib.get("from"), elem.attrib.get("to")
                if u is not None and v is not None:
                    lanes = elem.findall("lane")
                    length = float(lanes[0].attrib.get("length", "0")) if lanes else 0.0
                    speed = float(lanes[0].attrib.get("speed", "13.89")) if lanes else 13.89
                    edges[eid] = (u, v, length, speed, elem.attrib.get("type", ""))
            elem.clear()
        elif tag == "junction":
            jid = elem.attrib.get("id")
            if jid and "x" in elem.attrib and "y" in elem.attrib:
                jxy[jid] = (float(elem.attrib["x"]), float(elem.attrib["y"]))
            elem.clear()
    return edges, jxy


def parse_vehroutes(xml_path: Path, edges: dict, dep_lo: float, dep_hi: float, arr_hi: float):
    stats = Counter()
    simple_trips = []
    for _, elem in ET.iterparse(str(xml_path), events=("end",)):
        if elem.tag != "vehicle":
            continue
        stats["total_completed_all"] += 1
        vtype = elem.attrib.get("type", "")
        depart = float(elem.attrib.get("depart", "-1"))
        arrival = float(elem.attrib.get("arrival", "1e18"))
        if not (vtype.startswith("default_") or vtype.startswith("random_")):
            stats["skipped_non_passenger"] += 1
            elem.clear()
            continue
        if not (dep_lo <= depart < dep_hi and arrival <= arr_hi):
            stats["skipped_outside_window"] += 1
            elem.clear()
            continue

        r_elems = elem.findall(".//route")
        if not r_elems:
            stats["skipped_no_route"] += 1
            elem.clear()
            continue
        seq = [e for e in r_elems[-1].attrib.get("edges", "").split() if e in edges]
        if len(seq) < 2:
            stats["skipped_short_lt2"] += 1
            elem.clear()
            continue

        nodes = [edges[seq[0]][0]]
        contig = True
        for e in seq:
            u, v = edges[e][0], edges[e][1]
            if u != nodes[-1]:
                contig = False
                break
            nodes.append(v)
        if not contig:
            stats["skipped_non_contiguous"] += 1
            elem.clear()
            continue

        if len(set(seq)) != len(seq) or len(set(nodes)) != len(nodes):
            stats["cyclic_passenger_in_window"] += 1
            elem.clear()
            continue

        stats["kept_simple_passenger"] += 1
        simple_trips.append(seq)
        elem.clear()
    return simple_trips, dict(stats)


def lossless_contract(trips: list[list[str]], raw_edges: dict):
    active = set()
    start_edges, end_edges = set(), set()
    for seq in trips:
        active.update(seq)
        start_edges.add(seq[0])
        end_edges.add(seq[-1])

    in_e = defaultdict(list)
    out_e = defaultdict(list)
    for e in sorted(active):
        u, v = raw_edges[e][0], raw_edges[e][1]
        out_e[u].append(e)
        in_e[v].append(e)

    next_in_chain = {}
    prev_in_chain = {}
    for v, ins in in_e.items():
        outs = out_e.get(v, [])
        if len(ins) == 1 and len(outs) == 1:
            e1, e2 = ins[0], outs[0]
            if e1 != e2 and raw_edges[e1][0] != raw_edges[e2][1]:
                if e1 not in end_edges and e2 not in start_edges:
                    next_in_chain[e1] = e2
                    prev_in_chain[e2] = e1

    edge_to_macro = {}
    macro_edges = []
    for e in sorted(active):
        if e in prev_in_chain:
            continue
        chain = [e]
        seen = {e}
        cur = e
        while cur in next_in_chain and next_in_chain[cur] not in seen:
            nxt = next_in_chain[cur]
            if raw_edges[chain[0]][0] == raw_edges[nxt][1]:
                break
            chain.append(nxt)
            seen.add(nxt)
            cur = nxt
        mid = len(macro_edges)
        u0 = raw_edges[chain[0]][0]
        v1 = raw_edges[chain[-1]][1]
        tot_len = sum(raw_edges[x][2] for x in chain)
        macro_edges.append({"id": mid, "u": u0, "v": v1, "length_m": round(tot_len, 2), "raw_edges": chain})
        for x in chain:
            edge_to_macro[x] = mid

    con_trips = []
    for seq in trips:
        mseq = []
        i = 0
        while i < len(seq):
            mid = edge_to_macro[seq[i]]
            ch = macro_edges[mid]["raw_edges"]
            assert seq[i:i + len(ch)] == ch, "Contraction bijection assertion failed"
            mseq.append(mid)
            i += len(ch)
        assert len(set(mseq)) == len(mseq), "Contracted trip not simple"
        for a, b in zip(mseq, mseq[1:]):
            assert macro_edges[a]["v"] == macro_edges[b]["u"], "Contracted contiguity broken"
        con_trips.append(mseq)

    return macro_edges, con_trips


def taz_stats(macro_edges, con_trips, jxy, grid_m: int):
    def cell(jid):
        x, y = jxy[jid]
        return (int(math.floor(x / grid_m)), int(math.floor(y / grid_m)))

    od_cnt = Counter()
    origins = set()
    same_cell = 0
    for mseq in con_trips:
        o = cell(macro_edges[mseq[0]]["u"])
        d = cell(macro_edges[mseq[-1]]["v"])
        origins.add(o)
        od_cnt[(o, d)] += 1
        if o == d:
            same_cell += 1
    ge2_trips = sum(c for c in od_cnt.values() if c >= 2)
    return {
        "grid_m": grid_m,
        "active_origins": len(origins),
        "active_od_pairs": len(od_cnt),
        "same_zone_trips": same_cell,
        "trips_in_od_ge2": ge2_trips,
        "pct_trips_in_od_ge2": round(100.0 * ge2_trips / max(1, len(con_trips)), 2),
        "max_od_trips": max(od_cnt.values()) if od_cnt else 0,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Exp 8A: InTAS Evening-Peak (16:30-17:30) SUMO export & contraction.")
    p.add_argument("--scen-dir", type=Path, default=Path("/mnt/New_research1/Dataset/InTAS-master/scenario"))
    p.add_argument("--out", type=Path, default=Path("/mnt/New_research1/PathRisk/pathrisk_stage9d/outputs/exp8_intas_pm"))
    p.add_argument("--mode", choices=["smoke", "full"], default="smoke")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--skip-sim", action="store_true")
    args = p.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    if args.mode == "smoke":
        sim_begin, sim_end = 60900, 61500
        dep_lo, dep_hi, arr_hi = 60900.0, 61500.0, 61500.0
    else:
        sim_begin, sim_end = 58800, 63900
        dep_lo, dep_hi, arr_hi = 59400.0, 63000.0, 63900.0

    route_files, shard_meta = discover_route_files(args.scen_dir, float(sim_begin), float(sim_end))
    xml_out = args.out / f"vehroutes_pm_{args.mode}.xml"
    sim_s = 0.0
    if not (args.skip_sim and xml_out.exists()):
        sim_s = run_sumo(args.scen_dir, xml_out, route_files, sim_begin, sim_end, args.seed)

    t0 = time.perf_counter()
    raw_edges, jxy = parse_net(args.scen_dir / "ingolstadt.net.xml")
    raw_trips, parse_stats = parse_vehroutes(xml_out, raw_edges, dep_lo, dep_hi, arr_hi)
    macro_edges, con_trips = lossless_contract(raw_trips, raw_edges)

    link_cnt = Counter()
    turn_cnt = Counter()
    node_od = Counter()
    node_origins = set()
    for mseq in con_trips:
        for e in mseq:
            link_cnt[e] += 1
        for a, b in zip(mseq, mseq[1:]):
            turn_cnt[(a, b)] += 1
        o, d = macro_edges[mseq[0]]["u"], macro_edges[mseq[-1]]["v"]
        node_origins.add(o)
        node_od[(o, d)] += 1

    raw_active_edges = len({e for seq in raw_trips for e in seq})
    con_nodes = {m["u"] for m in macro_edges} | {m["v"] for m in macro_edges}
    raw_lens = sorted(len(s) for s in raw_trips)
    con_lens = sorted(len(s) for s in con_trips)
    cyc = parse_stats.get("cyclic_passenger_in_window", 0)
    kept = parse_stats.get("kept_simple_passenger", 0)

    summary = {
        "period": "evening_peak_1630_1730" if args.mode == "full" else "evening_peak_smoke_1655_1705",
        "mode": args.mode,
        "seed": args.seed,
        "selected_route_files": route_files,
        "route_shards_scanned": [s for s in shard_meta if s["selected"]],
        "sim_window_s": [sim_begin, sim_end],
        "depart_window_s": [dep_lo, dep_hi],
        "arrival_cutoff_s": arr_hi,
        "sim_wall_s": round(sim_s, 2),
        "extract_wall_s": round(time.perf_counter() - t0, 2),
        "parse_stats": parse_stats,
        "cyclic_pct_of_multi_edge_in_window": round(100.0 * cyc / max(1, cyc + kept), 2),
        "net_total_raw_edges": len(raw_edges),
        "active_raw_edges": raw_active_edges,
        "contracted_nodes": len(con_nodes),
        "contracted_edges": len(macro_edges),
        "active_turns": len(turn_cnt),
        "median_raw_edges_per_trip": raw_lens[len(raw_lens) // 2] if raw_lens else 0,
        "median_contracted_edges_per_trip": con_lens[len(con_lens) // 2] if con_lens else 0,
        "max_link_flow": max(link_cnt.values()) if link_cnt else 0,
        "links_ge_100_trips": sum(1 for c in link_cnt.values() if c >= 100),
        "links_ge_200_trips": sum(1 for c in link_cnt.values() if c >= 200),
        "links_ge_300_trips": sum(1 for c in link_cnt.values() if c >= 300),
        "node_level_od": {
            "active_origins": len(node_origins),
            "active_od_pairs": len(node_od),
            "trips_in_od_ge2": sum(c for c in node_od.values() if c >= 2),
            "pct_trips_in_od_ge2": round(100.0 * sum(c for c in node_od.values() if c >= 2) / max(1, len(con_trips)), 2),
        },
        "taz_grid_diagnostics": [taz_stats(macro_edges, con_trips, jxy, g) for g in (500, 1000, 1500, 2000)],
    }

    (args.out / f"summary_pm_{args.mode}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with gzip.open(args.out / f"clean_trips_pm_{args.mode}.json.gz", "wt", encoding="utf-8") as gz:
        json.dump({
            "summary": summary,
            "junction_xy": {k: jxy[k] for k in con_nodes if k in jxy},
            "macro_edges": macro_edges,
            "trips": con_trips,
        }, gz)

    print(json.dumps(summary, indent=2), flush=True)
    print(f"[DONE] Saved clean PM dataset to {args.out / f'clean_trips_pm_{args.mode}.json.gz'}", flush=True)


if __name__ == "__main__":
    main()
