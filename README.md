# PathRisk

**Quantifying Pairwise Route Co-Exposure Ambiguity in Urban Road Networks Under Aggregate and Anonymous Traffic Counts**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](requirements.txt)
[![Release v1.1.0](https://img.shields.io/badge/Release-v1.1.0-2f7d57.svg)](https://github.com/hanbaoyang1-ship-it/PathRisk/releases/tag/v1.1.0)

**PathRisk** is a solver-independent, dual-primal partial-identification framework for bounding baseline pairwise route co-exposure $R_{ab}(f)$ between non-adjacent links in urban road networks under aggregate origin--destination (OD) demands, loop link counts, and anonymous local intelligent transportation system (ITS) counts (`ANON_TURN`, target-anchored 3--5 link `WIN32`, and count-threshold-filtered feeds).

![PathRisk Static-Network Workflow](figures/fig2_framework.png)

---

## Release Overview (`v1.0.0` -> `v1.1.0`)

- **`v1.0.0` / `v1.0.1`**: Initial static TNTP equilibrium benchmark codebase (`code/`), internal SHA-256 contract suite (`run_all_selftests.py`), and consolidated 631-record submission ledger (`results/pathrisk_submission_ledger_v1.csv`).
- **`v1.1.0` (Current — Full Submission Archive)**: Adds all supplementary static revision audits (`Exp 1`--`Exp 6b`), dual-peak calibrated Ingolstadt SUMO microscopic simulation audits (`Exp 7`--`Exp 8`), exact arbitrary-precision integer/rational dual verification across all 600 InTAS cells (`Exp 9`), synchronized manuscript figures (`figures/fig1`--`fig7.png`), lightweight CSV/JSON result ledgers (`results/`), and an offline ledger verifier (`verify_repo.py`). Large pre-extracted trajectory and snapshot caches are attached to the [`v1.1.0` GitHub Release](https://github.com/hanbaoyang1-ship-it/PathRisk/releases/tag/v1.1.0) (`pathrisk_v1_1_release_assets.tar.gz`).

---

## Key Quantitative Findings

- **Arbitrary-Horizon Analytic Corridor Construction (`Proposition 1`, `Exp 1`):** For any integer window horizon $H \ge 2$ (verified via rational dual worlds and explicit LP across $H \in \{2, 3, 5, 8, 12\}$), a symmetric $(H+7)$-node, $(H+8)$-link BPR merge--corridor--split network at exact Wardrop equilibrium (gap $= 0$) leaves a **50.0 percentage-point (pp)** co-exposure width matching the Fréchet marginal bound even when OD demand, all link volumes, all turning counts, and all contiguous anonymous windows of lengths $1$--$H$ are fixed.
- **Five-City Static TNTP Benchmarks (`Table 2`--`3`, `Exp 2`, `Exp 6b`):** Across 150 hop-stratified pairs on five public [TNTP](https://github.com/bstabler/TransportationNetworks) networks (up to **20.55 million origin-DAG paths** on Barcelona), **46/150 (30.67%)** remain certified open under `OD_LINK` (median lower width **0.1943 pp**; 42/46 $\ge 0.01$ pp; 31/46 $\ge 0.10$ pp), where global MEUE select-link estimates incur a **48.24%** median worst-case relative error (normalized by the point estimate).
- **Full Legal Simple-Path Lifting (`Theorem 1`, `Stage 10.5`):** Anonymous turning counts (`ANON_TURN`) close **8/46 (17.4%)** open static pairs and up to 32 target-anchored 3--5 link windows (`WIN32`) close **17/46 (37.0%)** (**16/46** at $k_{\min}=50$, where `EMA s009` reopens with $L = 0.02413$ pp). All **58/58** closure records (25 independent jobs: 2 exact zero, 56 $\varepsilon$-closed) are certified in the full legal simple-path space ($U \le 9.10 \times 10^{-6}$ pp $< 10^{-5}$ pp).
- **Detector Measurement Error Sensitivity (`Table 4`--`5`, `Exp 3`, `Exp 4`, `Exp 6`):** Under nonlinear BPR gap limit $\le 10^{-4}$ and 1%--2% link/sensor tolerances (`N1`--`N3`), all **27/27** base cells (**81/81** nested audit records) certify open. Holding $(q, x)$ strictly fixed ($\delta_q = \delta_x = 0$), all 6 tested `OD_LINK`-closed control configurations (24 solves) remain closed across $\delta_w \le 2\%$, whereas all **6/6** tested sensor-dependent closures reopen at $\delta_w = 0.5\%$ with exact rational witnesses.
- **Scalability vs. Path-Space Baselines (`Table 6`, `Exp 5`):** Across 60 frozen tasks (5 networks $\times$ 4 pairs $\times$ 3 modes), PathRisk completes **60/60** tasks (vs. **54/60** for 600 s Column Generation and **45/60** for Explicit Path-LP), matching endpoints within $4.55 \times 10^{-14}$ pp with a **3.07$\times$** global (**32.41$\times$** on Barcelona) paired median speedup over Column Generation.
- **Dual-Peak Ingolstadt SUMO Validation (`Table 7`, `Exp 7`--`Exp 9`):** Across morning (`07:00--08:00`, $N = 10{,}560$) and evening (`16:30--17:30`, $N = 9{,}609$) peaks in [InTAS](https://github.com/silaslobo/InTAS) over two TAZ grids (`1.5 km` and `1.0 km`), exact arbitrary-precision rational dual-primal auditing across all **600 cells** encloses ground truth (`600/600`) and satisfies $L \le U^{\mathrm{exact}}$ (`365` closed = `247` exact zero + `118` $\varepsilon$-closed with $U^{\mathrm{exact}} \le 1.092 \times 10^{-9}$ pp; `234` exact rational open; `1` `unresolved`), places aggregate Turn-Markov estimates outside conditional `TURN+WIN32` intervals on **29/30** sampled pairs per peak, and leaves **7/10** morning and **8/10** evening $\ge 7$-step Far trunks open.

![InTAS Dual-Peak Microscopic Simulation Audit](figures/fig7_intas_microscopic.png)

---

## Paper-to-Artifact Mapping

| Manuscript Element | Code / Script (`code/`) | Archived Ledger (`results/`) |
|---|---|---|
| **Table 1 & Fig. 1** (General-$H$ BPR construction) | `code/exp1_general_counterexample.py` | `results/exp1_counterexample/` |
| **Table 2** (TNTP network stats & BPR gap audit) | `code/stage10_4/` | `results/stage10_4_full/`, `results/stage9d_all/` |
| **Table 3 & Fig. 3** (Unified 150 & full simple-path closures) | `code/run_stage9d.py`, `code/stage10_3/`, `code/stage10_5/` | `results/stage10_3_1/summary/unified150.csv`, `results/stage10_5_full/summary.csv` |
| **Fig. 4 & §5.2** (Fréchet tightening, delay variance, 138 crossings) | `code/exp2_frechet_and_decision.py`, `code/exp6b_threshold_witness_audit.py` | `results/exp2_frechet_decision/`, `results/exp6b_threshold_witness/` |
| **Table 4 & Fig. 5** (Nonlinear BPR noise & 324-cell `Gap x Noise`) | `code/stage10_4_1/`, `code/exp3_noise_gap_disentangle.py` | `results/stage10_4_1_full/unified81.csv`, `results/exp3_noise_gap_disentangle/` |
| **Table 5** (Fixed-$(q, x)$ local sensor tolerance audit) | `code/exp4_sensor_only_fixed_x.py`, `code/exp6_fixed_x_rational_witness.py` | `results/exp4_sensor_only_fixed_x/`, `results/exp6_fixed_x_rational_witness/` |
| **Table 6 & Fig. 6** (PathRisk vs. CG, Explicit LP, MEUE) | `code/stage10/`, `code/stage10_1/`, `code/stage10_2/`, `code/exp5_paired_baselines_and_audit.py` | `results/stage10_full/summary/`, `results/exp5_paired_audit/` |
| **Table 7 & Fig. 7** (InTAS AM/PM SUMO & 600-cell exact dual audit) | `code/exp7a_intas_extract.py`, `code/exp7b_v2_intas_audit.py`, `code/exp8a_intas_pm_extract.py`, `code/exp8b_intas_pm_audit.py`, `code/exp9_intas_exact_dual_verify.py` | `results/exp7_intas/`, `results/exp8_intas_pm/`, `results/exp9_intas_exact_dual/` |
| **Table A1 & A2** (Near-equilibrium stability & dual bundling) | `code/stage9e_tail_certificates.py`, `code/stage10_3/`, `code/run_stage9d.py` | `results/stage9d_all/summary/`, `results/stage9e_tail/`, `results/stage10_3_1/summary/` |

---

## Quick Offline Verification (< 15 Seconds, No External Data Required)

```bash
git clone --branch v1.1.0 https://github.com/hanbaoyang1-ship-it/PathRisk.git
cd PathRisk

# 1. Verify all v1.0/v1.0.1 internal SHA-256 source contracts & synthetic self-tests
python run_all_selftests.py

# 2. Independently audit all v1.1.0 CSV/JSON ledgers (Exp 1--Exp 9, 600 InTAS cells, L <= U)
python verify_repo.py
```

For full from-scratch reproduction (including downloading TNTP and InTAS or using the pre-built `pathrisk_v1_1_release_assets.tar.gz` cache), see [`REPRODUCE.md`](REPRODUCE.md) and [`results/RELEASE_ARTIFACTS.md`](results/RELEASE_ARTIFACTS.md).

---

## Repository Structure

```text
PathRisk/
├── code/                     # Core origin-DAG LP, integer DP, Theorem 1 lifting, Stage 10, and Exp 1--9 scripts
├── results/                  # Lightweight CSV/JSON certificate ledgers, SHA-256 manifests, and v1.0 ledger
├── figures/                  # Synchronized high-resolution manuscript figures (fig1--fig7)
├── run_all_selftests.py      # SHA-256 source contract verification and synthetic unit self-tests
├── verify_repo.py            # Offline audit of all Exp 1--Exp 9 ledgers and headline statistics
├── REPRODUCE.md              # Step-by-step instructions for fast cache replay and full reproduction
├── requirements.txt          # Locked Python dependencies (SciPy 1.15.3, highspy 1.11.0)
├── CITATION.cff              # Machine-readable citation metadata
└── LICENSE                   # MIT License
```

## License

This codebase and its accompanying certificate ledgers are released under the [MIT License](LICENSE). Third-party benchmark datasets ([TNTP](https://github.com/bstabler/TransportationNetworks) and [InTAS](https://github.com/silaslobo/InTAS)) remain governed by their respective upstream licenses.
