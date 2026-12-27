#!/usr/bin/env python3
"""
P1-5 (Paired runtime ratios on shared optimal baseline tasks across Stage 10/10.1/10.2)
and P0-6 (Authoritative 631-row ledger bound-consistency & scope audit).
Zero new LP solves; zero training epochs; runs in < 2 seconds.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np

NET_ORDER = ["SiouxFalls", "Eastern-Massachusetts", "Anaheim", "Winnipeg", "Barcelona"]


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


def load_merged_baselines(base_dir: Path) -> list[dict]:
    records = {}
    specs = [
        ("stage10_full_results.zip", {"network", "pair_id", "method", "observation", "status"}, "Stage10"),
        ("stage10_1_full_results.zip", {"network", "pair_id", "method", "observation", "status"}, "Stage10.1"),
        ("stage10_2_full_results.zip", {"network", "pair_id", "observation", "status", "timer_policy"}, "Stage10.2"),
    ]
    for zname, cols, rev in specs:
        zp = base_dir / zname
        if not zp.exists():
            raise FileNotFoundError(f"Missing required baseline archive: {zp}")
        for r in read_zip_csv_by_cols(zp, cols):
            meth = r.get("method", "cg")
            key = (r["network"], r["pair_id"], r["observation"], meth)
            records[key] = {
                "network": r["network"],
                "pair_id": r["pair_id"],
                "observation": r["observation"],
                "method": meth,
                "status": r["status"],
                "lp_lo_pp": to_float(r.get("lp_lo_pp")),
                "lp_hi_pp": to_float(r.get("lp_hi_pp")),
                "wall_s": to_float(r.get("process_wall_s") or r.get("wall_s")),
                "peak_rss_mb": to_float(r.get("peak_rss_mb")),
                "revision": rev,
            }
    return list(records.values())


def compute_paired_ratios(merged: list[dict]) -> tuple[list[dict], list[dict]]:
    pr_map = {
        (r["network"], r["pair_id"], r["observation"]): r
        for r in merged if r["method"] == "pathrisk"
    }
    pair_rows = []
    for r in merged:
        if r["method"] not in ("cg", "explicit") or r["status"] != "optimal":
            continue
        pr = pr_map[(r["network"], r["pair_id"], r["observation"])]
        if pr["status"] != "optimal":
            continue
        ratio = r["wall_s"] / pr["wall_s"]
        ep_diff = max(abs(r["lp_lo_pp"] - pr["lp_lo_pp"]), abs(r["lp_hi_pp"] - pr["lp_hi_pp"]))
        pair_rows.append({
            "network": r["network"],
            "pair_id": r["pair_id"],
            "observation": r["observation"],
            "baseline": r["method"],
            "revision": r["revision"],
            "pathrisk_wall_s": round(pr["wall_s"], 6),
            "baseline_wall_s": round(r["wall_s"], 6),
            "baseline_over_pathrisk_ratio": round(ratio, 6),
            "pathrisk_faster": ratio > 1.0,
            "max_endpoint_diff_pp": ep_diff,
        })

    summary_rows = []
    for base in ("cg", "explicit"):
        for scope_net in NET_ORDER + ["ALL_SHARED"]:
            sub = [
                x for x in pair_rows
                if x["baseline"] == base and (scope_net == "ALL_SHARED" or x["network"] == scope_net)
            ]
            total_tasks = 60 if scope_net == "ALL_SHARED" else 12
            if not sub:
                summary_rows.append({
                    "baseline": base, "network": scope_net, "shared_optimal": f"0/{total_tasks}",
                    "median_ratio": "", "min_ratio": "", "max_ratio": "",
                    "pathrisk_faster_count": 0, "baseline_faster_count": 0,
                    "max_endpoint_diff_pp": "",
                })
                continue
            ratios = [x["baseline_over_pathrisk_ratio"] for x in sub]
            diffs = [x["max_endpoint_diff_pp"] for x in sub]
            n_pr_fast = sum(x["pathrisk_faster"] for x in sub)
            summary_rows.append({
                "baseline": base,
                "network": scope_net,
                "shared_optimal": f"{len(sub)}/{total_tasks}",
                "median_ratio": round(float(np.median(ratios)), 4),
                "min_ratio": round(float(min(ratios)), 4),
                "max_ratio": round(float(max(ratios)), 4),
                "pathrisk_faster_count": n_pr_fast,
                "baseline_faster_count": len(sub) - n_pr_fast,
                "max_endpoint_diff_pp": f"{max(diffs):.3e}",
            })
    return pair_rows, summary_rows


def audit_ledger(ledger_path: Path) -> dict:
    with ledger_path.open("r", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    violations = []
    by_task_status = Counter()
    by_task_scope = Counter()
    for i, r in enumerate(rows, 1):
        by_task_status[(r["task"], r["status"])] += 1
        by_task_scope[(r["task"], r["model_scope"])] += 1
        if r["task"] == "Baseline_60":
            continue
        lo, hi = to_float(r.get("lower_pp")), to_float(r.get("upper_pp"))
        if lo is not None and hi is not None and lo > hi + 1e-9:
            violations.append({"row": i, "task": r["task"], "network": r["network"], "pair_id": r["pair_id"], "lo": lo, "hi": hi})
    return {
        "ledger_path": str(ledger_path),
        "total_rows": len(rows),
        "bound_violations_count": len(violations),
        "bound_violations": violations[:10],
        "counts_by_task_status": {f"{k[0]}::{k[1]}": v for k, v in sorted(by_task_status.items())},
        "counts_by_task_scope": {f"{k[0]}::{k[1]}": v for k, v in sorted(by_task_scope.items())},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="P1-5 paired baseline ratios + P0-6 ledger audit.")
    parser.add_argument("--dir", type=Path, default=Path("."), help="Folder with stage10*_full_results.zip")
    parser.add_argument("--ledger", type=Path, default=None, help="Optional pathrisk_submission_ledger_v1.csv")
    parser.add_argument("--out", type=Path, default=Path("outputs/exp5_paired_audit"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    merged = load_merged_baselines(args.dir)
    pair_rows, summary_rows = compute_paired_ratios(merged)

    for fname, data_rows in [
        ("paired_baseline_details.csv", pair_rows),
        ("paired_baseline_summary.csv", summary_rows),
    ]:
        with (args.out / fname).open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(data_rows[0].keys()))
            w.writeheader()
            w.writerows(data_rows)

    out_obj = {"paired_summary": summary_rows}
    if args.ledger is not None and args.ledger.exists():
        out_obj["ledger_audit"] = audit_ledger(args.ledger)

    (args.out / "audit_summary.json").write_text(json.dumps(out_obj, indent=2), encoding="utf-8")
    print("=== PAIRED RUNTIME RATIOS (baseline_wall_s / pathrisk_wall_s on shared optimal tasks) ===")
    for s in summary_rows:
        print(
            f"{s['baseline']:8s} | {s['network']:22s} | shared={s['shared_optimal']:5s} "
            f"| med={str(s['median_ratio']):>7s}x (min={str(s['min_ratio']):>6s}x, max={str(s['max_ratio']):>7s}x) "
            f"| PR faster={s['pathrisk_faster_count']}, base faster={s['baseline_faster_count']}"
        )
    if "ledger_audit" in out_obj:
        la = out_obj["ledger_audit"]
        print(f"\n=== LEDGER AUDIT === rows={la['total_rows']}, violations={la['bound_violations_count']}")
    print(f"[DONE] Saved to {args.out}")


if __name__ == "__main__":
    main()