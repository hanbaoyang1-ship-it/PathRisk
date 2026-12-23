# Reproducing & Independently Auditing PathRisk

## 1. Environment Setup

All experiments were executed on CPU with single-threaded BLAS (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`) and zero neural-network training epochs.

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## 2. Downloading Benchmark Networks (TNTP)

Download the five standard road network folders (`SiouxFalls`, `Eastern-Massachusetts`, `Anaheim`, `Winnipeg`, `Barcelona`) from the official [Transportation Networks for Research](https://github.com/bstabler/TransportationNetworks) repository into a local folder, e.g. `./data/TransportationNetworks`.

## 3. Running Synthetic Self-Tests (No TNTP Download Required)

```bash
python run_all_selftests.py
```

Or run individual stages directly from `code/`:

```bash
cd code
python selftest_stage9d.py
python stage9e_certified_lower.py --selftest
python stage10/selftest.py
python stage10_1/selftest.py
python stage10_2/selftest.py
python stage10_3/run_stage10_3.py --selftest
python stage10_4/run_stage10_4.py --selftest
python stage10_5/run_stage10_5.py --selftest
```

## 4. Independent Verify-Only Replay of Frozen Certificates

Download the frozen result archives attached to **GitHub Release `v1.0.0`** (see [`results/RELEASE_ARTIFACTS.md`](results/RELEASE_ARTIFACTS.md)) and extract them into `code/outputs/`. Then run independent exact verification from `code/`:

```bash
cd code
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

# Stage 9E: Verify 82 + 15 exact rational dual-world witnesses
python stage9e_certified_lower.py --mode full --verify-only --data-root ../data/TransportationNetworks
python stage9e_tail_certificates.py --verify-only --data-root ../data/TransportationNetworks

# Stage 10.3.1: Verify analytic BPR counterexample, EMA s009 strict censoring,
# rebuilt Winnipeg near-equilibrium (gap 5.87e-6), 104 closed controls, and 10 regression audits
python stage10_3/run_stage10_3.py --verify-only --data-root ../data/TransportationNetworks

# Stage 10.4 & 10.4.1: Verify full-graph shortest-path coverage and 81/81 actual nonlinear BPR noise witnesses
python stage10_4/run_stage10_4.py --verify-only --data-root ../data/TransportationNetworks
python stage10_4_1/run_stage10_4_1.py --verify-only --data-root ../data/TransportationNetworks

# Stage 10.5: Verify all 25 jobs / 58 historical sensor closures in the full legal simple-path space
python stage10_5/run_stage10_5.py --verify-only --data-root ../data/TransportationNetworks
```

## 5. Inspecting the Unified 631-Row Authoritative Ledger

All verified bounds across Stages 9D–10.5 are aggregated into `results/pathrisk_submission_ledger_v1.csv`, with every row audited for $L \le U$ consistency (`results/audit_summary.txt`).
