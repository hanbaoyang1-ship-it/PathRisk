# Frozen Experimental Archives (GitHub Release v1.0.0)

To keep git clone size lightweight (< 2 MB), the repository's `main` branch tracks the complete frozen source code (`code/`), the 631-row unified authoritative certificate ledger (`results/pathrisk_submission_ledger_v1.csv`), the automated consistency audit (`results/audit_summary.txt`), and publication figures (`figures/`).

Large frozen snapshots (`.npz`), raw JSON dual/primal certificates, and verification logs are archived as attached assets under **GitHub Release `v1.0.0`**:

| Release Asset | Contents | Approx. Size |
|---|---|---|
| `stage9d_full_outputs.zip` | Frozen interior reference snapshots (5 networks), unified 150-pair OD-link / D1 / D2 / D3 / D4 certificates, and SHA-256 manifests | 12.6 MB |
| `stage9e_full_results.zip` & `stage9e_tail_results.zip` | 82 + 15 exact rational dual-world non-identifiability witnesses | 0.3 MB |
| `stage10_1_full_results.zip` & `stage10_2_full_results.zip` | 60-task classical baseline comparison (Explicit Path-LP, persistent HiGHS Column Generation, global MEUE) | 0.6 MB |
| `stage10_3_1_full_results.zip` | Exact BPR counterexample, strict censoring audit (`EMA s009`), rebuilt Winnipeg near-eq snapshot (`gap = 5.87e-6`), and 10 regression audits | 1.7 MB |
| `stage10_4_full_results.zip` & `stage10_4_1_full_results.zip` | Full-graph shortest-path audits and 81/81 actual nonlinear BPR noise existence witnesses (`gap <= 1e-4`) | 0.2 MB |
| `stage10_5_full_results.zip` | Full legal simple-path closure certificates for all 25 jobs / 58 historical sensor closures | 0.6 MB |

## External Road Network Benchmark Data

Benchmark road networks are **not redistributed** here and should be downloaded directly from the public [Transportation Networks for Research (TNTP)](https://github.com/bstabler/TransportationNetworks) repository (`SiouxFalls`, `Eastern-Massachusetts`, `Anaheim`, `Winnipeg`, and `Barcelona`). Pass the local directory via `--data-root /path/to/TransportationNetworks`.
