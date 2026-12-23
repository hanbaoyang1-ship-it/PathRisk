# PathRisk

**Certifying Path-Level Co-Exposure Ambiguity Under Aggregate and Anonymous Traffic Observations**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](requirements.txt)

**PathRisk** is a solver-independent, mathematically exact **Screen–Solve–Verify** certification framework for bounding path-level co-exposure risk $R_{ab}(f)$ between non-adjacent links in static traffic networks under aggregate origin–destination (OD), link-flow, and anonymous local sensor observations (`ANON_TURN`, blind 3–5 link `WIN32`, and threshold-censored feeds).

![PathRisk Framework](figures/fig2_framework.png)

---

## Key Highlights

* **Exact Analytic Counterexample (`Proposition 1`):** On a 12-node, 13-link symmetric BPR merge–corridor–split network at exact Wardrop equilibrium (gap = 0), fixing OD demand, all link flows, all anonymous turns, and all 55 contiguous anonymous sub-path windows of length 1–5 still leaves co-exposure width locked at **50.0 percentage points (pp)**.
* **Unified 150-Pair Stratified Multi-Network Audit:** Across five [TNTP](https://github.com/bstabler/TransportationNetworks) road networks up to **20.55 million origin-DAG paths** (Barcelona), **46/150 (30.67%)** pairs are certified open under `OD_LINK` (median exact lower bound **0.1943 pp**; 31/46 $\ge$ 0.10 pp). Single-point maximum-entropy (MEUE) estimates incur a **48.24%** median worst-case relative error across open pairs.
* **Full Legal Simple-Path Certification (`Theorem 3`):** Anonymous turns close **8/46 (17.4%)** open pairs and blind `WIN32` windows close **17/46 (37.0%)** (16/46 at strict censoring threshold $k_{\min}=50$, where `EMA s009` reopens with $L = 0.02413$ pp). All **58/58** historical sensor closure records (25 independent jobs) are certified in the **full legal simple-path space** (maximum upper bound $9.10 \times 10^{-6}$ pp $< 10^{-5}$ pp).
* **Actual Nonlinear BPR Noise Audits:** Under 1%–2% measurement noise with outward-certified nonlinear BPR equilibrium gap $\le 10^{-4}$, **81/81** tested cells are certified open with exact rational witnesses.
* **Classical Baseline Scalability:** Across 60 frozen tasks (5 networks $\times$ 4 pairs $\times$ 3 observation regimes), PathRisk achieves **60/60** optimality (vs. **54/60** for 600 s persistent HiGHS Column Generation and **45/60** for Explicit Path-LP), with endpoint agreement within $4.55 \times 10^{-14}$ pp.

---

## Summary of Benchmark Networks & Unified Results

| Network | Nodes | Pos. Links | Origin-DAG Paths | Unified 150 (Open / Closed) | `ANON_TURN` Closed | `WIN32` ($k{=}0$) Closed | Full Simple-Path Max $U$ (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|
| SiouxFalls | 24 | 76 | 2,247 | 17 / 13 | 3 / 17 | 6 / 17 | $1.34 \times 10^{-8}$ |
| Eastern-Massachusetts (EMA) | 74 | 182 | 5,578 | 6 / 24 | 0 / 6 | 3 / 6 | $8.51 \times 10^{-10}$ |
| Anaheim | 416 | 858 | 12,884 | 3 / 27 | 1 / 3 | 1 / 3 | $1.54 \times 10^{-7}$ |
| Winnipeg | 1,052 | 2,454 | 315,994 | 12 / 18 | 1 / 12 | 2 / 12 | $9.00 \times 10^{-6}$ |
| Barcelona | 1,020 | 2,039 | 20,550,280 | 8 / 22 | 3 / 8 | 5 / 8 | $9.10 \times 10^{-6}$ |
| **Total** | — | — | — | **46 / 104** | **8 / 46 (17.4%)** | **17 / 46 (37.0%)** | **$9.10 \times 10^{-6}$** |

All 631 authoritative certificate records are consolidated in [`results/pathrisk_submission_ledger_v1.csv`](results/pathrisk_submission_ledger_v1.csv) with zero bound-consistency violations ($L \le U$ across all records; see [`results/audit_summary.txt`](results/audit_summary.txt)).

---

## Repository Structure

```text
PathRisk/
├── README.md                              # Overview and key findings
├── REPRODUCE.md                           # Step-by-step verification and replay guide
├── LICENSE                                # MIT License
├── CITATION.cff                           # Citation metadata
├── requirements.txt                       # Python dependencies
├── run_all_selftests.py                   # One-command synthetic self-test & SHA-256 contract runner
├── code/                                  # Byte-for-byte frozen SHA-256-locked source tree
│   ├── traffic_core.py, precision.py, ... # Core engine (Stage 9D)
│   ├── stage9e_certified_lower.py         # Exact rational dual-world lower witnesses (Stage 9E)
│   ├── stage9e_tail_certificates.py       # K50 reopening & near-eq witness extension
│   ├── stage10/                           # Classical Explicit Path-LP, CG, and MEUE baselines
│   ├── stage10_1/                         # Persistent HiGHS CG & vectorized MEUE
│   ├── stage10_2/                         # Cumulative-clock 600s CG budget verification
│   ├── stage10_3/                         # Analytic counterexample, strict censoring, rebuilt WPG near-eq, 10 regression audits
│   ├── stage10_4/                         # Outward BPR gap audit & full-graph shortest-path coverage
│   ├── stage10_4_1/                       # Targeted rational step-scaling repair (81/81 actual BPR noise)
│   └── stage10_5/                         # Three-tier full legal simple-path closure certification (58/58)
├── results/
│   ├── pathrisk_submission_ledger_v1.csv  # 631-row unified authoritative certificate ledger
│   ├── audit_summary.txt                  # Automated cross-stage consistency summary
│   └── RELEASE_ARTIFACTS.md               # Guide for heavy frozen archives in GitHub Releases
└── figures/                               # Publication-ready figures (Figs. 1–6)
```

---

## Quick Start (Self-Tests — No External Data Needed)

```bash
git clone https://github.com/hanbaoyang1-ship-it/PathRisk.git
cd PathRisk
pip install -r requirements.txt
python run_all_selftests.py
```

This runs all synthetic unit/regression tests across Stages 9D, 9E, and 10–10.5 (including duplicate-key witness rejection, analytic BPR counterexample, strict censoring semantics, variable-OD cap checks, and three-tier full simple-path certification) in under one minute.

For full multi-network verification and reproduction against the TNTP datasets and frozen GitHub Release archives, see **[`REPRODUCE.md`](REPRODUCE.md)**.

---

## Scope & Caveats

1. **Frozen SHA-256 source integrity:** Modules inside `code/` are preserved verbatim to maintain cryptographic SHA-256 audit compatibility with the frozen experimental manifests. (In particular, `Chicago-Sketch` remains listed in `traffic_core.py` solely for hash preservation; all reported experiments evaluate the 5 benchmark networks above.)
2. **Threshold censoring vs. formal privacy:** Release thresholds $k_{\min} \in \{0, 10, 50\}$ model deterministic minimum-count suppression and do not claim differential privacy.
3. **Noise-regime existence witnesses:** The 81/81 Stage 10.4.1 certificates prove mathematically valid *existence* lower bounds under actual nonlinear BPR equilibrium gap $\le 10^{-4}$ (with fixed OD demand), not global non-convex maximum widths.

---

## License & Citation

Released under the [MIT License](LICENSE). See [`CITATION.cff`](CITATION.cff) for BibTeX / CFF citation metadata.
