#!/usr/bin/env python3
"""
P1-2 (Fréchet bounds on 150 pairs + MEUE/Markov/Midpoint comparison on 46 open pairs)
and P1-1 (Unequal-delay simultaneous work-zone decision case: 150 x 3 = 450 records).
Zero new LP solves; zero training epochs; runs in ~2-10 seconds.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np

NET_ORDER = ["SiouxFalls", "Eastern-Massachusetts", "Anaheim", "Winnipeg", "Barcelona"]
UNIT = 2 ** 30

# Pre-registered illustrative dual-link added-delay scenarios (minutes)
DELAY_SCENARIOS = [
    ("S1_equal_10_10", 10.0, 10.0),
    ("S2_a_heavy_20_5", 20.0, 5.0),
    ("S3_b_heavy_5_20", 5.0, 20.0),
]

# Illustrative double-exposure avoidance thresholds (pp of total demand)
ILLUSTRATIVE_PP_THRESHOLDS = [0.10, 0.25, 0.50]


def to_float(v) -> float | None:
    if v is None:
        return None
    s = str(v).strip()
    if not s or s.lower() in {"none", "nan", "—", "-"}:
        return None
    return float(s)


def read_zip_csv_by_cols(zpath: Path, required: set[str]) -> list[dict]:
    with zipfile.ZipFile(zpath) as zf:
        for m in sorted(zf.namelist()):
            if not m.lower().endswith(".csv"):
                continue
            raw = zf.read(m).decode("utf-8-sig", errors="replace")
            rdr = csv.DictReader(io.StringIO(raw))
            if required.issubset(set(rdr.fieldnames or [])):
                return list(rdr)
    raise FileNotFoundError(f"CSV with columns {sorted(required)} not found in {zpath}")


def load_snapshot_link_flows(stage9d_full: Path) -> dict[str, dict]:
    out = {}

    def extract_x(npz_obj) -> np.ndarray:
        for key in ("x_int", "x", "link_flows", "link_flow", "b_link", "x_exact"):
            if key in npz_obj.files:
                arr = np.asarray(npz_obj[key])
                if arr.ndim == 1 and arr.size > 0:
                    return arr
        raise KeyError(f"No 1D link-flow array in snapshot.npz; keys={npz_obj.files}")

    if stage9d_full.is_file() and stage9d_full.suffix.lower() == ".zip":
        with zipfile.ZipFile(stage9d_full) as zf:
            names = zf.namelist()
            for net in NET_ORDER:
                meta_m = next(m for m in names if m.endswith(f"snapshots/ref/{net}/interior/meta.json"))
                npz_m = next(m for m in names if m.endswith(f"snapshots/ref/{net}/interior/snapshot.npz"))
                meta = json.loads(zf.read(meta_m).decode("utf-8-sig"))
                with np.load(io.BytesIO(zf.read(npz_m)), allow_pickle=True) as npz:
                    x_arr = extract_x(npz)
                out[net] = {"meta": meta, "x_arr": x_arr}
    elif stage9d_full.is_dir():
        for net in NET_ORDER:
            sdir = stage9d_full / "snapshots" / "ref" / net / "interior"
            meta = json.loads((sdir / "meta.json").read_text(encoding="utf-8-sig"))
            with np.load(sdir / "snapshot.npz", allow_pickle=True) as npz:
                x_arr = extract_x(npz)
            out[net] = {"meta": meta, "x_arr": x_arr}
    else:
        raise FileNotFoundError(f"--stage9d-full not found: {stage9d_full}")

    for info in out.values():
        q_trips = float(info["meta"]["Q"]) / UNIT
        x_arr = info["x_arr"].astype(np.float64)
        info["Q_trips"] = q_trips
        info["x_trips"] = (x_arr / UNIT) if float(np.max(x_arr)) > q_trips * 100.0 else x_arr
    return out


def load_pair_edges(base_dir: Path, u150: list[dict]) -> dict[tuple[str, str], tuple[int, int]]:
    mapping = {}
    for r in u150:
        if r.get("a") not in (None, "") and r.get("b") not in (None, ""):
            mapping[(r["network"], r["pair_id"])] = (int(r["a"]), int(r["b"]))

    z9d = base_dir / "stage9d_results.zip"
    if z9d.exists():
        for r in read_zip_csv_by_cols(z9d, {"network", "pair_id", "a", "b"}):
            mapping[(r["network"], r["pair_id"])] = (int(r["a"]), int(r["b"]))

    z103 = base_dir / "stage10_3_1_full_results.zip"
    if len(mapping) < len(u150) and z103.exists():
        with zipfile.ZipFile(z103) as zf:
            for m in zf.namelist():
                if "/raw/" not in m or not m.endswith(".json"):
                    continue
                obj = json.loads(zf.read(m).decode("utf-8-sig"))
                net, pid = obj.get("network"), obj.get("pair_id")
                a, b = obj.get("a"), obj.get("b")
                if a is None and isinstance(obj.get("target"), (list, tuple)) and len(obj["target"]) == 2:
                    a, b = obj["target"]
                if net and pid and a is not None and b is not None:
                    mapping[(net, pid)] = (int(a), int(b))

    missing = [(r["network"], r["pair_id"]) for r in u150 if (r["network"], r["pair_id"]) not in mapping]
    if missing:
        raise RuntimeError(f"Missing (a,b) edge IDs for {len(missing)} pairs (e.g. {missing[:5]}).")
    return mapping


def load_endpoints_150(base_dir: Path, u150: list[dict]) -> dict[tuple[str, str], tuple[float, float]]:
    ep = {}
    for r in read_zip_csv_by_cols(base_dir / "stage9d_results.zip", {"network", "pair_id", "od_lp_lo_pp", "od_lp_hi_pp"}):
        ep[(r["network"], r["pair_id"])] = (float(r["od_lp_lo_pp"]), float(r["od_lp_hi_pp"]))

    z103 = base_dir / "stage10_3_1_full_results.zip"
    with zipfile.ZipFile(z103) as zf:
        for m in zf.namelist():
            if "/raw/" not in m or not m.endswith(".json"):
                continue
            obj = json.loads(zf.read(m).decode("utf-8-sig"))
            net, pid = obj.get("network"), obj.get("pair_id")
            if not net or not pid or (net, pid) in ep:
                continue
            lo = to_float(obj.get("od_lp_lo_pp") or obj.get("lp_lo_pp") or obj.get("r_lo_pp"))
            hi = to_float(obj.get("od_lp_hi_pp") or obj.get("lp_hi_pp") or obj.get("r_hi_pp"))
            rref = to_float(obj.get("r_markov_pp") or obj.get("r_ref_pp"))
            uw = to_float(obj.get("upper_pp"))
            if lo is not None and hi is not None:
                ep[(net, pid)] = (lo, hi)
            elif rref is not None and uw is not None:
                ep[(net, pid)] = (max(0.0, rref - uw), min(100.0, rref + uw))
    return ep


def delay_var(pa: float, pb: float, pab: float, da: float, db: float) -> float:
    return (da ** 2) * pa * (1.0 - pa) + (db ** 2) * pb * (1.0 - pb) + 2.0 * da * db * (pab - pa * pb)


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run P1-2 (Fréchet & point baselines) and P1-1 (decision case).")
    parser.add_argument("--dir", type=Path, required=True, help="Folder containing frozen result ZIPs")
    parser.add_argument("--stage9d-full", type=Path, required=True,
                        help="Path to stage9d_full_outputs.zip OR unpacked outputs/stage9d_all")
    parser.add_argument("--out", type=Path, default=Path("outputs/exp2_frechet_decision"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    u150 = read_zip_csv_by_cols(
        args.dir / "stage10_3_1_full_results.zip",
        {"network", "pair_id", "stratum", "classification", "lower_pp", "upper_pp"},
    )
    d1_46 = read_zip_csv_by_cols(
        args.dir / "stage9d_results.zip",
        {"network", "pair_id", "od_lp_lo_pp", "od_lp_hi_pp", "exact_lower_pp", "r_markov_pp"},
    )
    meue_pts = {}
    for zname in ("stage10_full_results.zip", "stage10_1_full_results.zip"):
        for r in read_zip_csv_by_cols(args.dir / zname, {"network", "pair_id", "meue_pp"}):
            meue_pts[(r["network"], r["pair_id"])] = r

    snaps = load_snapshot_link_flows(args.stage9d_full)
    edge_map = load_pair_edges(args.dir, u150)
    ep_map = load_endpoints_150(args.dir, u150)

    # 1. P1-2a: Fréchet bounds vs PathRisk width (150 pairs)
    frechet_rows = []
    for r in u150:
        net, pid = r["network"], r["pair_id"]
        a, b = edge_map[(net, pid)]
        Q = snaps[net]["Q_trips"]
        xa, xb = float(snaps[net]["x_trips"][a]), float(snaps[net]["x_trips"][b])
        pa, pb = xa / Q, xb / Q
        fr_lo = max(0.0, pa + pb - 1.0) * 100.0
        fr_hi = min(pa, pb) * 100.0
        fr_w = fr_hi - fr_lo
        pr_u, pr_l = float(r["upper_pp"]), float(r["lower_pp"])
        tight = fr_w - pr_u
        frechet_rows.append({
            "network": net, "pair_id": pid, "stratum": r["stratum"],
            "classification": r["classification"], "a": a, "b": b,
            "Q_trips": round(Q, 4), "x_a": round(xa, 4), "x_b": round(xb, 4),
            "p_a_pp": round(pa * 100.0, 6), "p_b_pp": round(pb * 100.0, 6),
            "frechet_lo_pp": round(fr_lo, 8), "frechet_hi_pp": round(fr_hi, 8),
            "frechet_width_pp": round(fr_w, 8),
            "pathrisk_lower_pp": pr_l, "pathrisk_upper_pp": pr_u,
            "tightening_pp": round(tight, 8),
            "tightening_pct": round(100.0 * tight / fr_w, 4) if fr_w > 0 else 0.0,
        })
    write_csv(args.out / "p1_2_frechet_150.csv", frechet_rows)

    # 2. P1-2b: MEUE vs Markov vs Midpoint (46 open pairs)
    pt_rows = []
    for r in d1_46:
        net, pid = r["network"], r["pair_id"]
        Q = snaps[net]["Q_trips"]
        lo, hi = float(r["od_lp_lo_pp"]), float(r["od_lp_hi_pp"])
        w = hi - lo
        mid = 0.5 * (lo + hi)
        mk = float(r["r_markov_pp"])
        meue = float(meue_pts[(net, pid)]["meue_pp"])
        w_meue = max(abs(meue - lo), abs(hi - meue))
        w_mk = max(abs(mk - lo), abs(hi - mk))
        w_mid = 0.5 * w
        pt_rows.append({
            "network": net, "pair_id": pid, "stratum": r["stratum"],
            "Q_trips": round(Q, 4), "R_lo_pp": lo, "R_hi_pp": hi, "width_pp": w,
            "width_trips": round(Q * w / 100.0, 2),
            "meue_pp": meue, "markov_pp": mk, "midpoint_pp": mid,
            "meue_worst_abs_pp": w_meue, "meue_worst_trips": round(Q * w_meue / 100.0, 2),
            "meue_rel_over_est_pct": (100.0 * w_meue / meue) if meue > 0 else float("inf"),
            "meue_rel_over_hi_pct": (100.0 * w_meue / hi) if hi > 0 else 0.0,
            "markov_worst_abs_pp": w_mk,
            "markov_rel_over_est_pct": (100.0 * w_mk / mk) if mk > 0 else float("inf"),
            "midpoint_worst_abs_pp": w_mid, "midpoint_worst_trips": round(Q * w_mid / 100.0, 2),
            "midpoint_rel_over_hi_pct": (100.0 * w_mid / hi) if hi > 0 else 0.0,
        })
    write_csv(args.out / "p1_2_point_estimators_46.csv", pt_rows)

    # 3. P1-1: Simultaneous work-zone unequal-delay decision case (150 x 3 = 450)
    dec_rows = []
    disagree_counts = defaultdict(int)
    for fr in frechet_rows:
        net, pid = fr["network"], fr["pair_id"]
        Q = fr["Q_trips"]
        pa, pb = fr["p_a_pp"] / 100.0, fr["p_b_pp"] / 100.0
        r_lo, r_hi = ep_map.get((net, pid), (None, None))
        meue_r = to_float(meue_pts.get((net, pid), {}).get("meue_pp"))

        if r_lo is not None and r_hi is not None:
            for th in ILLUSTRATIVE_PP_THRESHOLDS:
                if meue_r is not None and (meue_r < th <= r_hi):
                    disagree_counts[f"meue_below_but_worst_exceeds_{th:.2f}pp"] += 1

        for sc_name, da, db in DELAY_SCENARIOS:
            mean_d = da * pa + db * pb
            v_lo = delay_var(pa, pb, r_lo / 100.0, da, db) if r_lo is not None else None
            v_hi = delay_var(pa, pb, r_hi / 100.0, da, db) if r_hi is not None else None
            v_ratio = (v_hi / v_lo) if (v_lo and v_lo > 0 and v_hi is not None) else None
            dec_rows.append({
                "network": net, "pair_id": pid, "classification": fr["classification"],
                "scenario": sc_name, "d_a_min": da, "d_b_min": db,
                "Q_trips": round(Q, 4), "mean_delay_min": round(mean_d, 6),
                "R_lo_pp": r_lo, "R_hi_pp": r_hi,
                "double_delay_trips_lo": round(Q * r_lo / 100.0, 2) if r_lo is not None else "",
                "double_delay_trips_hi": round(Q * r_hi / 100.0, 2) if r_hi is not None else "",
                "double_delay_trips_spread": round(Q * (r_hi - r_lo) / 100.0, 2) if (r_lo is not None and r_hi is not None) else "",
                "var_lo_min2": round(v_lo, 6) if v_lo is not None else "",
                "var_hi_min2": round(v_hi, 6) if v_hi is not None else "",
                "var_ratio_hi_over_lo": round(v_ratio, 6) if v_ratio is not None else "",
                "meue_pp": meue_r if meue_r is not None else "",
            })
    write_csv(args.out / "p1_1_decision_450.csv", dec_rows)

    summary = {
        "frechet_150": {
            "count": len(frechet_rows),
            "median_frechet_width_pp": float(np.median([r["frechet_width_pp"] for r in frechet_rows])),
            "median_pathrisk_upper_pp": float(np.median([r["pathrisk_upper_pp"] for r in frechet_rows])),
            "median_tightening_pct": float(np.median([r["tightening_pct"] for r in frechet_rows])),
        },
        "point_estimators_46": {
            "count": len(pt_rows),
            "median_width_trips": float(np.median([r["width_trips"] for r in pt_rows])),
            "max_width_trips": float(np.max([r["width_trips"] for r in pt_rows])),
            "meue_median_worst_abs_pp": float(np.median([r["meue_worst_abs_pp"] for r in pt_rows])),
            "midpoint_median_worst_abs_pp": float(np.median([r["midpoint_worst_abs_pp"] for r in pt_rows])),
            "meue_median_rel_over_est_pct": float(np.median([r["meue_rel_over_est_pct"] for r in pt_rows])),
            "meue_median_rel_over_hi_pct": float(np.median([r["meue_rel_over_hi_pct"] for r in pt_rows])),
        },
        "decision_case_450": {
            "records": len(dec_rows),
            "endpoints_resolved_pairs": len(ep_map),
            "illustrative_threshold_disagreements_on_open": dict(disagree_counts),
        },
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"[DONE] Saved P1-2 & P1-1 outputs to {args.out}")


if __name__ == "__main__":
    main()