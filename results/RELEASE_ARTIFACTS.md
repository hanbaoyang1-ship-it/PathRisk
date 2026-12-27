# PathRisk Release Artifacts & Ledger Index

## 1. Tracked Lightweight Ledgers (Inside Git Repository `results/`)

### Legacy `v1.0.0` Static Benchmark Ledger (Retained for Provenance)
- `results/pathrisk_submission_ledger_v1.csv` — Consolidated 631-record static benchmark certificate ledger.
- `results/audit_summary.txt` — Summary audit report for `v1.0.0`.

### `v1.1.0` Complete Revision & Dual-Peak InTAS Ledgers
- `results/stage9d_all/` — Stage 9D manifests and summaries (`task_d1_markov_privacy.csv`, `task_d2_noise_cases.csv`, `task_d3_neareq_1e5.csv`, `task_d4_bundle_fair.csv`).
- `results/stage9e_tail/` — Tail rational lower-bound witness summary (`summary.csv`).
- `results/stage10_full/`, `results/stage10_1/`, `results/stage10_2/` — PathRisk vs. Column Generation, Explicit Path-LP, and global MEUE summaries.
- `results/stage10_3_1/` — Unified 150-pair stratified cohort (`summary/unified150.csv`), rebuilt Winnipeg near-equilibrium tasks, and manifest.
- `results/stage10_4_full/`, `results/stage10_4_1_full/` — Outward BPR gap audit, 13 SiouxFalls full-simple controls, and 81 nonlinear BPR noise records (`unified81.csv`).
- `results/stage10_5_full/` — All 25 independent full-simple-path lifting jobs covering 58 sensor closure records (`summary.csv`, `verification.json`).
- `results/exp1_counterexample/` — General-$H$ ($H \in \{2,3,5,8,12\}$) exact rational & explicit-LP verification (`general_H_counterexample.csv`).
- `results/exp2_frechet_decision/` — 150-pair Fréchet tightening, 46-pair point-estimator errors, and 450 pre-rerouting delay-variance scenarios.
- `results/exp3_noise_gap_disentangle/` — 324-cell `Gap x Noise` grid (`disentangle_full.csv`).
- `results/exp4_sensor_only_fixed_x/` & `results/exp6_fixed_x_rational_witness/` — Fixed-$(q, x)$ local sensor tolerance upper bounds (48 solves) and rational dual-world witnesses (18 records + JSON witnesses).
- `results/exp5_paired_audit/` — Paired single-process speedup ratios across 54 shared CG and 45 shared Explicit optimal tasks.
- `results/exp6b_threshold_witness/` — Exact rational dual-world endpoints and 138 threshold-crossing checks.
- `results/exp7_intas/` — Morning-peak InTAS (`07:00--08:00`, $N=10{,}560$) trajectory stats and 300-cell dual-TAZ audit (`exp7b_v2_intas_audit_full.csv`).
- `results/exp8_intas_pm/` — Evening-peak InTAS (`16:30--17:30`, $N=9{,}609$) trajectory stats and 300-cell dual-TAZ audit (`exp8b_pm_intas_audit_full.csv`).
- `results/exp9_intas_exact_dual/` — Exact arbitrary-precision integer/rational dual upper-bound verification across all 600 InTAS cells (`exp9_intas_exact_dual_600.csv`, `exp9_intas_exact_dual_summary.json`).

---

## 2. Binary Release Asset (Attached to GitHub Release `v1.1.0`)

Because binary `.npz` snapshots and compressed microscopic trajectories should not bloat Git history, they are published as a GitHub Release attachment on tag `v1.1.0`:

- **`pathrisk_v1_1_release_assets.tar.gz`**:
  - SHA-256: `5f525c314f0644a6c8b30c8f2181ffac87ca2fd3a7860ddcfda4b2d2f8332394`
  - `outputs/exp7_intas/clean_trips_full.json.gz`
  - `outputs/exp8_intas_pm/clean_trips_pm_full.json.gz`
  - `outputs/stage9d_all/snapshots/`
  - `outputs/stage10_3_1/snapshots/`

Third-party raw networks (`TransportationNetworks` and `InTAS`) and raw SUMO `*.xml` outputs are intentionally excluded; see `REPRODUCE.md` for official upstream URLs.
