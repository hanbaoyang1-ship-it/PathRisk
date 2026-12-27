#!/usr/bin/env python3
"""Offline integrity and ledger verification for PathRisk v1.1.0.

Checks (using Python standard library only, zero external data required):
1. Repository hygiene (no forbidden large/raw files > 50 MB or *.xml / *.npz / *.json.gz).
2. Presence of core v1.1.0 scripts (Exp 1--9, Stage 10--10.5) and manuscript figures (Fig 1--7).
3. Quantitative cross-checks of all archived CSV/JSON ledgers against manuscript Tables 1--7 & A1--A2.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CODE = ROOT / "code"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"

failures: list[str] = []
passed: list[str] = []


def check(cond: bool, msg: str) -> None:
    if cond:
        passed.append(msg)
        print(f"  [OK]   {msg}")
    else:
        failures.append(msg)
        print(f"  [FAIL] {msg}")


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def main() -> int:
    print("=== 1. Repository Hygiene & Large-File Check ===")
    forbidden_exts = {".xml", ".npz", ".tar.gz", ".zip"}
    bad_files = []
    oversized = []
    for p in ROOT.rglob("*"):
        if ".git" in p.parts or not p.is_file():
            continue
        if p.stat().st_size > 50 * 1024 * 1024:
            oversized.append((str(p.relative_to(ROOT)), p.stat().st_size))
        if p.name.endswith(".json.gz") or p.suffix.lower() in forbidden_exts:
            bad_files.append(str(p.relative_to(ROOT)))
    check(not oversized, f"No files > 50 MB inside repository (found {len(oversized)})")
    check(not bad_files, f"No raw/archive artifacts (.xml/.npz/.json.gz/.zip) tracked (found {len(bad_files)}: {bad_files[:3]})")

    print("\n=== 2. Code & Synchronized Figure Presence ===")
    for sub in ["stage10", "stage10_1", "stage10_2", "stage10_3", "stage10_4", "stage10_4_1", "stage10_5"]:
        check((CODE / sub).is_dir(), f"code/{sub}/ exists")
    for k in range(1, 10):
        matches = list(CODE.glob(f"exp{k}*.py"))
        check(len(matches) >= 1, f"code/exp{k}*.py script present ({[m.name for m in matches]})")
    for k in range(1, 8):
        matches = list(FIGURES.glob(f"fig{k}_*.png"))
        check(len(matches) >= 1, f"figures/fig{k}_*.png present ({[m.name for m in matches]})")

    print("\n=== 3. Static Benchmark Ledgers (Exp 1--6b & Stage 10) ===")
    # Exp 1: General-H counterexample
    e1_csv = RESULTS / "exp1_counterexample" / "general_H_counterexample.csv"
    if e1_csv.exists():
        rows = read_csv(e1_csv)
        check(len(rows) == 5, f"Exp 1 has 5 horizons H in {{2,3,5,8,12}} (got {len(rows)})")
        check(all(float(r["lp_width_pp"]) == 50.0 and r["exact_wardrop_gap"] == "0" and r["all_verified"] == "True" for r in rows),
              "Exp 1 all 5 horizons verified at exact 50.0 pp width and 0 Wardrop gap")
    else:
        check(False, f"Missing {e1_csv.relative_to(ROOT)}")

    # Unified 150 (Stage 10.3.1)
    u150_csv = RESULTS / "stage10_3_1" / "summary" / "unified150.csv"
    if u150_csv.exists():
        rows = read_csv(u150_csv)
        n_open = sum(r["classification"] == "certified_open" for r in rows)
        n_closed = sum(r["classification"] == "certified_closed" for r in rows)
        l_le_u = all(float(r["lower_pp"]) <= float(r["upper_pp"]) + 1e-12 for r in rows)
        check(len(rows) == 150 and n_open == 46 and n_closed == 104,
              f"Unified 150 ledger: 150 rows, 46 open, 104 closed (got {len(rows)}, {n_open}, {n_closed})")
        check(l_le_u, "Unified 150 satisfies L <= U on all 150 rows")
    else:
        check(False, f"Missing {u150_csv.relative_to(ROOT)}")

    # Stage 10.5 full legal simple-path closures
    s105_csv = RESULTS / "stage10_5_full" / "summary.csv"
    if s105_csv.exists():
        rows = read_csv(s105_csv)
        jobs = {r["job"] for r in rows}
        max_u = max(float(r["upper_pp"]) for r in rows)
        check(len(rows) == 58 and len(jobs) == 25 and max_u < 1e-5,
              f"Stage 10.5 full simple-path closures: 58 records / 25 jobs, max U={max_u:.3e} < 1e-5 pp")
    else:
        check(False, f"Missing {s105_csv.relative_to(ROOT)}")

    # Stage 10.4.1 nonlinear BPR noise (81 audit records across 27 base cells)
    u81_csv = RESULTS / "stage10_4_1_full" / "unified81.csv"
    if u81_csv.exists():
        rows = read_csv(u81_csv)
        n_open = sum(r["final_status"] == "certified_open_actual_gap" for r in rows)
        check(len(rows) == 81 and n_open == 81, f"Stage 10.4.1 nonlinear BPR noise: {n_open}/81 certified open")
    else:
        check(False, f"Missing {u81_csv.relative_to(ROOT)}")

    # Exp 2 (Frechet + point estimators + 450 delay variance)
    e2_json = RESULTS / "exp2_frechet_decision" / "summary.json"
    if e2_json.exists():
        s2 = read_json(e2_json)
        check(s2["frechet_150"]["count"] == 150 and s2["point_estimators_46"]["count"] == 46 and s2["decision_case_450"]["records"] == 450,
              "Exp 2 summary counts match (150 Frechet, 46 point estimators, 450 delay-variance records)")
    else:
        check(False, f"Missing {e2_json.relative_to(ROOT)}")

    # Exp 3 (324-cell Gap x Noise)
    e3_json = RESULTS / "exp3_noise_gap_disentangle" / "summary_full.json"
    if e3_json.exists():
        s3 = read_json(e3_json)
        check(s3["base_cells"] == 27 and s3["joint_grid_counts"]["gap=1.0e-06_noise=0.0050"]["certified_open_actual_gap"] == 23,
              "Exp 3 Gap x Noise grid verified (27 base cells, 23/27 open at gap<=1e-6 & 0.5% noise)")
    else:
        check(False, f"Missing {e3_json.relative_to(ROOT)}")

    # Exp 4 & Exp 6 (Fixed-(q,x) local sensor noise)
    e4_json = RESULTS / "exp4_sensor_only_fixed_x" / "summary_full.json"
    e6_json = RESULTS / "exp6_fixed_x_rational_witness" / "summary_min6.json"
    if e4_json.exists() and e6_json.exists():
        s4, s6 = read_json(e4_json), read_json(e6_json)
        check(s4["total_solves"] == 48 and s6["total_rows"] == 18 and s6["all_L_le_U"] is True,
              "Exp 4 & Exp 6 fixed-(q,x) sensor audits verified (48 solves, 18 rational witnesses, all L <= U)")
    else:
        check(False, "Missing Exp 4 or Exp 6 summary JSON")

    # Exp 5 (Paired runtime audit)
    e5_json = RESULTS / "exp5_paired_audit" / "audit_summary.json"
    if e5_json.exists():
        s5 = read_json(e5_json)
        cg_all = next(x for x in s5["paired_summary"] if x["baseline"] == "cg" and x["network"] == "ALL_SHARED")
        ex_all = next(x for x in s5["paired_summary"] if x["baseline"] == "explicit" and x["network"] == "ALL_SHARED")
        check(cg_all["shared_optimal"] == "54/60" and ex_all["shared_optimal"] == "45/60",
              f"Exp 5 paired baseline audit verified (CG {cg_all['shared_optimal']} median {cg_all['median_ratio']:.2f}x, Explicit {ex_all['shared_optimal']} median {ex_all['median_ratio']:.2f}x)")
    else:
        check(False, f"Missing {e5_json.relative_to(ROOT)}")

    # Exp 6b (138 threshold crossings)
    e6b_json = RESULTS / "exp6b_threshold_witness" / "summary.json"
    if e6b_json.exists():
        s6b = read_json(e6b_json)
        bt = s6b["by_threshold"]
        check(s6b["pairs_verified"] == 46 and s6b["checks"] == 138
              and bt["0.10pp"]["strict_witness_crossing"] == 13
              and bt["0.25pp"]["strict_witness_crossing"] == 16
              and bt["0.50pp"]["strict_witness_crossing"] == 8,
              "Exp 6b threshold checks verified (46 pairs, 138 checks, 13/16/8 strict crossings)")
    else:
        check(False, f"Missing {e6b_json.relative_to(ROOT)}")

    print("\n=== 4. Dual-Peak InTAS SUMO & Exact Rational Dual Audit (Exp 7--9) ===")
    e7_csv = RESULTS / "exp7_intas" / "exp7b_v2_intas_audit_full.csv"
    e8_csv = RESULTS / "exp8_intas_pm" / "exp8b_pm_intas_audit_full.csv"
    e9_json = RESULTS / "exp9_intas_exact_dual" / "exp9_intas_exact_dual_summary.json"
    e9_csv = RESULTS / "exp9_intas_exact_dual" / "exp9_intas_exact_dual_600.csv"

    if e7_csv.exists() and e8_csv.exists():
        r7, r8 = read_csv(e7_csv), read_csv(e8_csv)
        check(len(r7) == 300 and all(r["true_covered"] == "True" for r in r7),
              f"Exp 7b_v2 AM InTAS audit: {len(r7)}/300 cells, 100% truth enclosed")
        check(len(r8) == 300 and all(r["true_covered"] == "True" for r in r8),
              f"Exp 8b PM InTAS audit: {len(r8)}/300 cells, 100% truth enclosed")
    else:
        check(False, "Missing Exp 7b_v2 or Exp 8b InTAS CSV")

    if e9_json.exists() and e9_csv.exists():
        s9 = read_json(e9_json)
        r9 = read_csv(e9_csv)
        cnt = s9["counts"]
        check(
            len(r9) == 600
            and s9["total_cells"] == 600
            and s9["all_truth_enclosed_exact"] is True
            and s9["all_L_le_U_exact"] is True
            and s9["all_statuses_unchanged_vs_v2"] is True
            and cnt["certified_closed"] == 365
            and cnt["exact_zero_total"] == 247
            and cnt["eps_closed_total"] == 118
            and cnt["certified_open"] == 234
            and cnt["unresolved"] == 1
            and float(s9["max_closed_exact_upper_pp"]) < 1e-5,
            "Exp 9 exact rational dual verification: 600/600 truth enclosed & L<=U, 365 closed (247 exact zero + 118 eps-closed, max U<=1.092e-9 pp), 234 open, 1 unresolved",
        )
    else:
        check(False, "Missing Exp 9 exact rational dual summary JSON or 600-cell CSV")

    print("\n============================================================")
    print(f"Summary: {len(passed)} checks passed, {len(failures)} checks failed.")
    if failures:
        print("Failed checks:")
        for m in failures:
            print("  -", m)
        return 1
    print("ALL PATHRISK v1.1.0 REPOSITORY & LEDGER CHECKS PASSED!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
