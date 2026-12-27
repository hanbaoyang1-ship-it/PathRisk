# Reproducing PathRisk (`v1.1.0`)

This guide covers three reproduction tiers, ordered from fastest (offline ledger & contract checks) to complete from-scratch execution.

## Environment Requirements

- **OS / Hardware**: Tested on 8-core x86_64 Linux (and offline verification tested on Windows 10/11).
- **Python**: Python 3.10 with dependencies in `requirements.txt` (`scipy==1.15.3`, `highspy==1.11.0`, `numpy`, `matplotlib`):
  ```bash
  pip install -r requirements.txt
  ```
- **Microscopic Simulation (only required for Tier 3 `Exp 7a` / `Exp 8a`)**: Eclipse SUMO 1.12.0 (`sumo` binary on `PATH`, with `export SUMO_HOME=/usr/share/sumo` and `--xml-validation never` for offline runs).

---

## Tier 1: Fast Offline Verification (< 15 Seconds, Zero External Downloads)

Verify internal SHA-256 source contracts, synthetic unit self-tests, and every archived CSV/JSON ledger backing Tables 1--7 and Tables A1--A2:

```bash
python run_all_selftests.py
python verify_repo.py
```

---

## Tier 2: Re-Running `Exp 1`--`Exp 9` From Pre-Built `v1.1.0` Release Caches

To skip the ~1 hour SUMO microscopic simulations and static BFW snapshot construction, download `pathrisk_v1_1_release_assets.tar.gz` from the [`v1.1.0` GitHub Release](https://github.com/hanbaoyang1-ship-it/PathRisk/releases/tag/v1.1.0) and extract it inside `code/`:

```bash
cd code
tar -xzf /path/to/pathrisk_v1_1_release_assets.tar.gz
```

This populates:
- `code/outputs/exp7_intas/clean_trips_full.json.gz` (morning peak, $N = 10{,}560$ filtered simple-path trajectories)
- `code/outputs/exp8_intas_pm/clean_trips_pm_full.json.gz` (evening peak, $N = 9{,}609$ filtered simple-path trajectories)
- `code/outputs/stage9d_all/snapshots/` and `code/outputs/stage10_3_1/snapshots/` (frozen static TNTP snapshots)

You can then immediately re-run the exact arbitrary-precision 600-cell InTAS dual verification (`Exp 9`, ~9 min on 6 cores):

```bash
python exp9_intas_exact_dual_verify.py \
  --am-gz outputs/exp7_intas/clean_trips_full.json.gz \
  --am-csv ../results/exp7_intas/exp7b_v2_intas_audit_full.csv \
  --pm-gz outputs/exp8_intas_pm/clean_trips_pm_full.json.gz \
  --pm-csv ../results/exp8_intas_pm/exp8b_pm_intas_audit_full.csv \
  --out outputs/exp9_intas_exact_dual \
  --workers 6
```

Similarly, the general-$H$ analytic BPR counterexample (`Exp 1`) requires no external network files and runs in seconds:

```bash
python exp1_general_counterexample.py
```

---

## Tier 3: Complete From-Scratch Reproduction (Including TNTP & InTAS SUMO)

1. **Download Third-Party Benchmark Datasets** (not redistributed in this repository):
   - **TNTP Static Networks**: Clone `https://github.com/bstabler/TransportationNetworks` (networks used: `SiouxFalls`, `Eastern-Massachusetts`, `Anaheim`, `Winnipeg`, `Barcelona`).
   - **InTAS Ingolstadt SUMO Scenario**: Clone `https://github.com/silaslobo/InTAS` (scenario directory `InTAS/scenario`).
2. **Run Static Pipelines (`Stage 9D`--`Stage 10.5` and `Exp 1`--`Exp 6b`)**:
   - Pass `--data-root <path-to-TransportationNetworks>` where scripts accept a dataset path flag (historical manifests record original server paths for SHA-256 provenance).
   - For single-threaded runtime comparisons (`Table 6`), enforce `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1`.
3. **Run Dual-Peak InTAS SUMO Extraction & Audits (`Exp 7`--`Exp 9`)**:
   - Ensure `export SUMO_HOME=/usr/share/sumo` is set for Eclipse SUMO 1.12.0.
   - Run morning-peak extraction (`exp7a_intas_extract.py`) and dual-TAZ audit (`exp7b_v2_intas_audit.py`), followed by evening-peak extraction and audit (`bash run_exp8_pm_pipeline.sh full 6`), and finally `exp9_intas_exact_dual_verify.py --workers 6`.
