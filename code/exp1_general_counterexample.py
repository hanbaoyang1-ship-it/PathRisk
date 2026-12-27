#!/usr/bin/env python3
"""
P0-3: Exact rational + explicit-LP verification of the generalized Proposition 1
(merge-corridor-split counterexample for arbitrary finite local window length H).
Zero training epochs; runs in < 2 seconds on CPU.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import time
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
from scipy.optimize import linprog


def bpr_cost_exact(x: Fraction, t0: Fraction = Fraction(1, 1),
                   b: Fraction = Fraction(3, 20), cap: Fraction = Fraction(100, 1)) -> Fraction:
    ratio = x / cap
    return t0 * (1 + b * (ratio ** 4))


def verify_general_H(H: int) -> dict:
    assert H >= 2, "H must be >= 2 to include all turning counts (length 2)."
    Q = Fraction(100, 1)

    # Nodes: O=0, D=1, entry mid=(2,3), corridor=(4 .. 4+H), exit mid=(5+H, 6+H)
    c_start = 4
    c_end = 4 + H
    ex_top = c_end + 1
    ex_bot = c_end + 2

    edges = [
        (0, 2), (2, c_start),          # 0, 1: top entry
        (0, 3), (3, c_start),          # 2, 3: bottom entry
    ]
    corridor_ids = []
    for i in range(H):
        corridor_ids.append(len(edges))
        edges.append((c_start + i, c_start + i + 1))
    e_ex_top1 = len(edges); edges.append((c_end, ex_top))
    e_ex_top2 = len(edges); edges.append((ex_top, 1))
    e_ex_bot1 = len(edges); edges.append((c_end, ex_bot))
    e_ex_bot2 = len(edges); edges.append((ex_bot, 1))

    # 4 simple O-D paths of length H + 4
    p1 = (0, 1, *corridor_ids, e_ex_top1, e_ex_top2)  # top -> top (hits a & b)
    p2 = (0, 1, *corridor_ids, e_ex_bot1, e_ex_bot2)  # top -> bot
    p3 = (2, 3, *corridor_ids, e_ex_top1, e_ex_top2)  # bot -> top
    p4 = (2, 3, *corridor_ids, e_ex_bot1, e_ex_bot2)  # bot -> bot
    paths = [p1, p2, p3, p4]

    target_a = 0
    target_b = e_ex_top1
    h_vec = [1 if (target_a in p and target_b in p) else 0 for p in paths]
    assert h_vec == [1, 0, 0, 0]

    f_ref = [Fraction(25), Fraction(25), Fraction(25), Fraction(25)]
    f_hi = [Fraction(50), Fraction(0), Fraction(0), Fraction(50)]
    f_lo = [Fraction(0), Fraction(50), Fraction(50), Fraction(0)]

    # 1. Exact link flows & Wardrop cost equality
    def link_flows(f):
        xf = [Fraction(0)] * len(edges)
        for fp, p in zip(f, paths):
            for e in p:
                xf[e] += fp
        return xf

    x_ref, x_hi, x_lo = link_flows(f_ref), link_flows(f_hi), link_flows(f_lo)
    assert x_ref == x_hi == x_lo, "Link flows must match identically."

    costs = [bpr_cost_exact(xe) for xe in x_ref]
    path_costs = [sum(costs[e] for e in p) for p in paths]
    assert len(set(path_costs)) == 1, "All 4 paths must have identical Wardrop cost."
    route_cost = path_costs[0]
    tstt = sum(x_ref[e] * costs[e] for e in range(len(edges)))
    sptt = Q * route_cost
    assert tstt == sptt, "Exact Wardrop gap must be 0."

    # 2. Enumerate ALL contiguous sub-path windows of length 1..H
    windows = []
    seen = set()
    for p in paths:
        for L in range(1, H + 1):
            for i in range(len(p) - L + 1):
                w = p[i : i + L]
                if w not in seen:
                    seen.add(w)
                    windows.append(w)

    def window_counts(f):
        out = {}
        for w in windows:
            Lw = len(w)
            val = Fraction(0)
            for fp, p in zip(f, paths):
                if any(p[i : i + Lw] == w for i in range(len(p) - Lw + 1)):
                    val += fp
            out[w] = val
        return out

    wc_ref, wc_hi, wc_lo = window_counts(f_ref), window_counts(f_hi), window_counts(f_lo)
    assert wc_ref == wc_hi == wc_lo, "All windows of length 1..H must be invariant."

    # 3. Exact co-exposure & Fréchet upper width check
    r_hi = Fraction(100) * sum(h * fp for h, fp in zip(h_vec, f_hi)) / Q
    r_lo = Fraction(100) * sum(h * fp for h, fp in zip(h_vec, f_lo)) / Q
    width_exact = r_hi - r_lo
    pa, pb = x_ref[target_a] / Q, x_ref[target_b] / Q
    frechet_lo = max(Fraction(0), pa + pb - 1) * 100
    frechet_hi = min(pa, pb) * 100
    frechet_width = frechet_hi - frechet_lo
    assert width_exact == Fraction(50) == frechet_width

    # 4. Independent explicit LP check (OD + all length 1..H windows)
    A_rows = [[1.0, 1.0, 1.0, 1.0]]
    b_rows = [float(Q)]
    for w in windows:
        Lw = len(w)
        row = [
            1.0 if any(p[i : i + Lw] == w for i in range(len(p) - Lw + 1)) else 0.0
            for p in paths
        ]
        A_rows.append(row)
        b_rows.append(float(wc_ref[w]))

    A_eq = np.array(A_rows, dtype=float)
    b_eq = np.array(b_rows, dtype=float)
    c_obj = np.array([100.0 * h / float(Q) for h in h_vec], dtype=float)
    opts = {"threads": 1}
    res_min = linprog(c_obj, A_eq=A_eq, b_eq=b_eq, bounds=(0, None), method="highs", options=opts)
    res_max = linprog(-c_obj, A_eq=A_eq, b_eq=b_eq, bounds=(0, None), method="highs", options=opts)
    assert res_min.success and res_max.success
    lp_width = (-res_max.fun) - res_min.fun
    assert abs(lp_width - 50.0) < 1e-11

    return {
        "H": H,
        "nodes": H + 7,
        "links": len(edges),
        "path_length": H + 4,
        "num_paths": len(paths),
        "num_windows_1_to_H": len(windows),
        "exact_route_cost": f"{route_cost.numerator}/{route_cost.denominator}",
        "exact_route_cost_float": float(route_cost),
        "exact_wardrop_gap": "0",
        "exact_width_pp": f"{width_exact.numerator}/{width_exact.denominator}",
        "frechet_width_pp": f"{frechet_width.numerator}/{frechet_width.denominator}",
        "lp_width_pp": round(lp_width, 12),
        "all_verified": True,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify general-H merge-corridor-split counterexample.")
    parser.add_argument("--H-list", type=int, nargs="+", default=[2, 3, 5, 8, 12])
    parser.add_argument("--out", type=Path, default=Path("outputs/exp1_counterexample"))
    args = parser.parse_args()

    t0 = time.perf_counter()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = [verify_general_H(H) for H in args.H_list]

    csv_path = args.out / "general_H_counterexample.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    summary = {
        "task": "P0-3_general_H_counterexample",
        "elapsed_s": round(time.perf_counter() - t0, 4),
        "all_verified": all(r["all_verified"] for r in rows),
        "results": rows,
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    for r in rows:
        print(
            f"H={r['H']:2d} | nodes={r['nodes']:2d} links={r['links']:2d} "
            f"| windows(1..H)={r['num_windows_1_to_H']:3d} "
            f"| cost={r['exact_route_cost']} | width={r['exact_width_pp']} pp "
            f"(LP={r['lp_width_pp']:.6f}, Frechet={r['frechet_width_pp']})"
        )
    print(f"[DONE] Saved to {args.out} in {summary['elapsed_s']}s")


if __name__ == "__main__":
    main()