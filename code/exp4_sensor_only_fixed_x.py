#!/usr/bin/env python3
"""
P0-5 (Disentanglement Part 2): Sensor-only measurement noise (0%, 0.5%, 1%, 2%)
under STRICTLY FIXED link flows (delta_x = 0) and OD demands (delta_q = 0),
where BPR costs and actual nonlinear Wardrop gap remain identical to the
machine-precision reference snapshot (<= 1.65e-12).

Evaluates all 12 exact-R0-closed local-sensor cells from Stage 10.4 Group C:
  - 6 OD_LINK-closed controls (s000 in SiouxFalls, Anaheim, Winnipeg x 2 modes)
  - 6 sensor-closed OD_LINK-open cells (SF s001/s004, Anaheim s025, WPG s007)
Zero training epochs; strictly single-threaded.
"""
from __future__ import annotations

import os, sys
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_k] = "1"

import argparse
import csv
import json
import time
from collections import Counter
from fractions import Fraction as F
from pathlib import Path

NOISE_LEVELS = [0.0, 0.005, 0.01, 0.02]
THRESH = F(1, 100000)


def extract_metric(res: dict, *keys):
    for k in keys:
        if k in res and res[k] is not None:
            v = res[k]
            if isinstance(v, F):
                return float(v)
            if isinstance(v, (list, tuple)) and len(v) == 2:
                return float(F(int(v[0]), int(v[1])))
            try:
                return float(v)
            except Exception:
                return str(v)
    return ""


def main() -> None:
    parser = argparse.ArgumentParser(description="P0-5: Sensor-only noise under strictly fixed (q, x).")
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    parser.add_argument("--data-root", type=Path, default=Path("/mnt/New_research1/Dataset/TransportationNetworks"))
    parser.add_argument("--mode", choices=["smoke", "full"], default="smoke")
    parser.add_argument("--lp-time", type=float, default=120.0)
    parser.add_argument("--out", type=Path, default=Path("outputs/exp4_sensor_only_fixed_x"))
    args = parser.parse_args()

    root = args.repo_root.resolve()
    snap_root = (root / "outputs" / "stage9d_all").resolve()
    sys.path.insert(0, str(root))
    sys.path.insert(0, str(root / "stage10_4"))

    import run_stage10_4 as old  # type: ignore
    from stage9d_core import (  # type: ignore
        exact_markov_turns_and_windows,
        solve_and_certify_general_turn,
        solve_and_certify_general_window,
    )

    args.out.mkdir(parents=True, exist_ok=True)
    cells = [
        c for c in old.REF["cells"]
        if c["mode"] in ("anon_turn", "win32") and c["proof_kind"] == "product_R2"
    ]
    if args.mode == "smoke":
        # 1 OD_LINK-closed control + 1 sensor-closed cell on SiouxFalls
        cells = [
            c for c in cells
            if c["network"] == "SiouxFalls" and (
                (c["pair_id"] == "s000" and c["mode"] == "win32")
                or (c["pair_id"] == "s001" and c["mode"] == "win32")
            )
        ]

    print(
        f"[PLAN] mode={args.mode} | cells={len(cells)} | noise_levels={NOISE_LEVELS} "
        f"| total_solves={len(cells)*len(NOISE_LEVELS)} | delta_x=0, delta_q=0 | 0 training epochs",
        flush=True,
    )
    t0 = time.perf_counter()
    worlds = {}
    rows = []

    for ci, c in enumerate(cells, 1):
        net, pid, mode = c["network"], c["pair_id"], c["mode"]
        a, b = int(c["a"]), int(c["b"])
        role = "od_link_closed_control" if pid == "s000" else "sensor_closed_od_open"
        if net not in worlds:
            worlds[net] = old.load_world_cache_9d(args.data_root, snap_root, net, "ref", "interior", audit_paths=True)
        W = worlds[net]
        n, z, g, c_dim, shortest_dim, S_dim, _, Q, weights = W[0], W[1], W[2], W[3], W[4], W[5], W[6], W[7], W[8]
        patterns = [tuple(map(int, p)) for p in c["patterns"]]
        tl, th, wl, wh = exact_markov_turns_and_windows(n, z["q"], z["oo"], z["ee"], z["w"], patterns)

        for dw in NOISE_LEVELS:
            ts = time.perf_counter()
            if mode == "anon_turn":
                res = solve_and_certify_general_turn(
                    n, g, z["x"], weights, c_dim, shortest_dim, S_dim, Q, a, b,
                    tl, th,
                    delta_x=0.0, delta_t=dw, delta_q=0.0, ue_eps=None,
                    threshold=THRESH, time_limit=args.lp_time,
                )
            else:
                res = solve_and_certify_general_window(
                    n, g, z["x"], weights, c_dim, shortest_dim, S_dim, Q, a, b,
                    patterns, wl, wh,
                    delta_x=0.0, delta_w=dw, delta_q=0.0, ue_eps=None,
                    threshold=THRESH, time_limit=args.lp_time,
                )
            if isinstance(res, tuple): res = res[0]
            wall = round(time.perf_counter() - ts, 4)
            lp_lo = extract_metric(res, "lp_lo_pp", "min_pp", "lo_pp")
            lp_hi = extract_metric(res, "lp_hi_pp", "max_pp", "hi_pp")
            lp_w = extract_metric(res, "lp_width_pp", "width_pp")
            cert_u = extract_metric(res, "cert_upper_pp", "upper_pp", "cert_pp", "certified_upper_pp")
            if lp_w == "" and isinstance(lp_lo, float) and isinstance(lp_hi, float):
                lp_w = max(0.0, lp_hi - lp_lo)
            status = res.get("status", res.get("lp_status", "unknown"))
            closed_flag = isinstance(cert_u, float) and cert_u <= float(THRESH)

            rows.append({
                "network": net,
                "pair_id": pid,
                "role": role,
                "mode": mode,
                "delta_x": 0.0,
                "delta_q": 0.0,
                "delta_sensor": dw,
                "status": status,
                "lp_lo_pp": lp_lo,
                "lp_hi_pp": lp_hi,
                "lp_width_pp": lp_w,
                "cert_upper_pp": cert_u,
                "certified_closed_dag": closed_flag,
                "wall_s": wall,
                "raw_keys": ";".join(sorted(k for k in res.keys() if not isinstance(res[k], (list, dict)))),
            })
            print(
                f"  [{ci:2d}/{len(cells)}] {net:10s} {pid} {mode:9s} ({role[:6]}) "
                f"dw={dw:5.3f} | lp_w={str(lp_w)[:10]:>10s} | cert_U={str(cert_u)[:10]:>10s} "
                f"| closed={closed_flag} | {wall:.2f}s",
                flush=True,
            )

    out_csv = args.out / f"sensor_only_fixed_x_{args.mode}.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    agg = {}
    for r in rows:
        k = f"{r['role']}__dw={r['delta_sensor']:.3f}"
        agg.setdefault(k, Counter())["closed" if r["certified_closed_dag"] else "open_lp"] += 1

    summary = {
        "mode": args.mode,
        "total_solves": len(rows),
        "counts_by_role_and_noise": {k: dict(v) for k, v in sorted(agg.items())},
        "wall_s": round(time.perf_counter() - t0, 3),
    }
    (args.out / f"summary_{args.mode}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    print(f"[DONE] Saved to {args.out}", flush=True)


if __name__ == "__main__":
    main()