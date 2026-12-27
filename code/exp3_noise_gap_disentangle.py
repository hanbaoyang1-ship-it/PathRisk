#!/usr/bin/env python3
"""
P0-5: Exact disentanglement of detector noise (0%, 0.5%, 1%, 2%) vs actual
nonlinear BPR equilibrium gap tolerance (1e-6, 1e-5, 1e-4) on the frozen
Stage 10.4 C cohort (27 base cells -> 324 joint cells + 54 sensor-only controls).

Zero training epochs; zero new LP solves; exact Fraction arithmetic throughout.
"""
from __future__ import annotations

import os, sys
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_k] = "1"

import argparse
import copy
import csv
import json
import time
from collections import Counter
from fractions import Fraction as F
from pathlib import Path

THRESH = F(1, 100000)  # 1e-5 pp
GAP_GRID = [F(1, 10**6), F(1, 10**5), F(1, 10**4)]
NOISE_GRID = [F(0, 1), F(5, 1000), F(1, 100), F(2, 100)]
DEN_GRID = [1, 2, 4, 8, 16, 32, 64]


def f_rat(v) -> F:
    return F(int(v[0]), int(v[1]))


def rat(x: F) -> list[str]:
    return [str(x.numerator), str(x.denominator)]


def scale_cell(c: dict, den: int) -> dict:
    if den == 1:
        return copy.deepcopy(c)
    c2 = copy.deepcopy(c)
    p = c2["proof"]
    p["exact_lower_pp"] = rat(f_rat(p["exact_lower_pp"]) / den)
    for name in ("positive_witness", "negative_witness"):
        p[name] = [[key, rat(f_rat(v) / den)] for key, v in p[name]]
    return c2


def load_world_for_net(old_mod, net: str, data_root: Path):
    snap_root = Path("outputs/stage9d_all").resolve()
    return old_mod.load_world_cache_9d(data_root, snap_root, net, "ref", "interior", audit_paths=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="P0-5: Noise x Nonlinear BPR Gap Disentanglement")
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    parser.add_argument("--data-root", type=Path, default=Path("/mnt/New_research1/Dataset/TransportationNetworks"))
    parser.add_argument("--mode", choices=["smoke", "full"], default="smoke")
    parser.add_argument("--out", type=Path, default=Path("outputs/exp3_noise_gap_disentangle"))
    args = parser.parse_args()

    root = args.repo_root.resolve()
    s104 = root / "stage10_4"
    sys.path.insert(0, str(root))
    sys.path.insert(0, str(s104))

    import run_stage10_4 as old  # type: ignore
    from noise_audit import audit_cell  # type: ignore

    args.out.mkdir(parents=True, exist_ok=True)
    cells = list(old.REF["cells"])
    if args.mode == "smoke":
        cells = [c for c in cells if c["network"] == "SiouxFalls" and c["pair_id"] == "s000"]

    print(f"[PLAN] mode={args.mode} | base_cells={len(cells)} | dens={DEN_GRID} | 0 training epochs", flush=True)
    t0 = time.perf_counter()

    # Cache loaded worlds per network
    worlds = {}
    candidates_by_cell = {}

    for idx, c in enumerate(cells, 1):
        net = c["network"]
        if net not in worlds:
            worlds[net] = load_world_for_net(old, net, args.data_root)
        W = worlds[net]
        kind = c["proof_kind"]
        base_width = f_rat(c["proof"]["exact_lower_pp"])
        dens = DEN_GRID if kind == "product_R2" else [1]

        cands = []
        for den in dens:
            if base_width / den <= THRESH:
                continue
            c_scaled = scale_cell(c, den)
            res_list = audit_cell(W, c_scaled)
            r0 = res_list[0]
            dev = r0["deviation"]
            gaps = r0["actual_gaps"]
            max_link_ratio = max(f_rat(d["link_ratio"]) for d in dev)
            max_sensor_ratio = max(f_rat(d["sensor_ratio"]) for d in dev)
            any_zero_viol = any(d["zero_violation"] for d in dev)
            max_gap_upper = max(f_rat(g["gap_upper"]) for g in gaps)
            cands.append({
                "den": den,
                "width": f_rat(r0["old_lower_pp"]),
                "max_link_ratio": max_link_ratio,
                "max_sensor_ratio": max_sensor_ratio,
                "any_zero_viol": any_zero_viol,
                "max_gap_upper": max_gap_upper,
            })
        key = (c["network"], c["pair_id"], c["mode"])
        candidates_by_cell[key] = (c, cands)
        print(f"  [{idx:2d}/{len(cells)}] {net} {c['pair_id']} {c['mode']} ({kind}): audited {len(cands)} alpha candidates", flush=True)

    # Evaluate exact (gap_limit, delta_x, delta_w) grid from audited candidates
    rows = []

    def eval_setting(exp_name: str, c: dict, cands: list[dict], gap_lim: F, dx: F, dw: F):
        valid = [
            cd for cd in cands
            if (not cd["any_zero_viol"])
            and cd["max_link_ratio"] <= dx
            and cd["max_sensor_ratio"] <= dw
            and cd["max_gap_upper"] <= gap_lim
            and cd["width"] > THRESH
        ]
        if valid:
            best = max(valid, key=lambda cd: (cd["width"], -cd["den"]))
            rows.append({
                "experiment": exp_name,
                "network": c["network"],
                "pair_id": c["pair_id"],
                "mode": c["mode"],
                "proof_kind": c["proof_kind"],
                "gap_limit": f"{float(gap_lim):.1e}",
                "delta_x": f"{float(dx):.4f}",
                "delta_w": f"{float(dw):.4f}",
                "status": "certified_open_actual_gap",
                "alpha_denominator": best["den"],
                "lower_pp": f"{float(best['width']):.12g}",
                "exact_lower_frac": f"{best['width'].numerator}/{best['width'].denominator}",
                "max_gap_upper": f"{float(best['max_gap_upper']):.10g}",
                "max_link_ratio": f"{float(best['max_link_ratio']):.10g}",
                "max_sensor_ratio": f"{float(best['max_sensor_ratio']):.10g}",
            })
        else:
            rows.append({
                "experiment": exp_name,
                "network": c["network"],
                "pair_id": c["pair_id"],
                "mode": c["mode"],
                "proof_kind": c["proof_kind"],
                "gap_limit": f"{float(gap_lim):.1e}",
                "delta_x": f"{float(dx):.4f}",
                "delta_w": f"{float(dw):.4f}",
                "status": "not_certified_by_scaled_witness",
                "alpha_denominator": "",
                "lower_pp": "",
                "exact_lower_frac": "",
                "max_gap_upper": "",
                "max_link_ratio": "",
                "max_sensor_ratio": "",
            })

    for key in sorted(candidates_by_cell):
        c, cands = candidates_by_cell[key]
        # 1. Joint grid: 3 gap limits x 4 noise levels = 12 per cell (324 total in full)
        for g in GAP_GRID:
            for n in NOISE_GRID:
                eval_setting("joint_grid", c, cands, g, n, n)
        # 2. Sensor-only relaxation (fixed link flow dx=0) at gap=1e-4
        if c["mode"] != "od_link":
            for n in (F(5, 1000), F(1, 100), F(2, 100)):
                eval_setting("sensor_only_fixed_x", c, cands, F(1, 10**4), F(0, 1), n)

    out_csv = args.out / f"disentangle_{args.mode}.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # Aggregate 2D summary table (gap_limit x noise)
    grid_counts = {}
    for r in rows:
        if r["experiment"] == "joint_grid":
            gk = f"gap={r['gap_limit']}_noise={r['delta_x']}"
            grid_counts.setdefault(gk, Counter())[r["status"]] += 1

    sensor_only_counts = Counter(r["status"] for r in rows if r["experiment"] == "sensor_only_fixed_x")
    summary = {
        "mode": args.mode,
        "base_cells": len(cells),
        "total_evaluated_rows": len(rows),
        "joint_grid_counts": {k: dict(v) for k, v in sorted(grid_counts.items())},
        "sensor_only_fixed_x_counts": dict(sensor_only_counts),
        "wall_s": round(time.perf_counter() - t0, 3),
    }
    (args.out / f"summary_{args.mode}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    print(f"[DONE] Saved {out_csv}", flush=True)


if __name__ == "__main__":
    main()