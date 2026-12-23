# PathRisk Stage 10.4.1 — exact targeted witness repair

## Purpose
Stage 10.4 server run: 67/81 original witness certifications succeeded,
14 failed on 5 base cells. This package preserves ALL 67 successful
records byte-for-byte at the JSON object level. It does not recalculate
the original A/B experiments or change their conclusions.

The five repair jobs were fixed from the actual server run before
executing the repair. For each, replay alpha=1 (must exactly match the
archive), then evaluate alpha in {1/2,1/4,1/8,1/16}. Scale both signed
product-flow witnesses in rational arithmetic. Reuse the original
Stage10.4 exact_checker, actual nonlinear BPR gap enclosure, strict
sensor/link noise checks and fixed OD checks. A candidate wins only if
both feasible worlds pass every condition and their exact risk width
exceeds 1e-5 percentage points. Compare all tested candidates, regardless
of monotonicity. Retain the maximum certified lower width of tested
candidates per regime, but never replace an original successful row.
If none passes, keep original noncertified status; never infer closure.

The alpha grid is an explicitly post-hoc repair search on the observed
failed witnesses, not a pre-registered independent test or nonlinear
global optimizer. A positive certificate proves existence, not optimal
risk interval width or practically large ambiguity. The original 81
records correspond to 27 base cells and 3 correlated regimes. R4
permits OD errors but all witnesses here keep OD fixed; the result does
not measure sensitivity to OD perturbations.

## Required files
Existing project /mnt/New_research1/PathRisk/pathrisk_stage9d
with the original stage10_4 directory, outputs/stage9d_all, and the
UNCHANGED outputs/stage10_4_full produced by your server and uploaded
as stage10_4_full_results.zip. Required TNTP data at original path.
No new dependencies and no new training. lock.json contains SHA256 of
the exact server manifest, summary files and all 45 raw jobs; original
Stage10.4 code/reference and original Stage9D inputs are also validated.
If any hash mismatches, do NOT disable the check. Restore the exact
matching input from the uploaded archive using a separate directory
and supply --stage104-root. This is intentional reproducibility protection.

## Run
    cd /mnt/New_research1/PathRisk/pathrisk_stage9d
    conda activate traffic_rl_clean
    unzip -n pathrisk_stage10_4_1.zip
    python -u stage10_4_1/run_stage10_4_1.py --selftest

Use the same output directory for smoke and full to reuse the work:

    python -u stage10_4_1/run_stage10_4_1.py --mode smoke --workers 1       --out outputs/stage10_4_1_full --resume

Smoke: one job, three cell-regime records, five candidate audits (one
old proof replay plus four scaled choices). A unified 81-row ledger
contains original retained and still-pending rows as well. Smoke only
certifies the three selected failed rows; do not report it as full.

    python -u stage10_4_1/run_stage10_4_1.py --mode full --workers 1       --out outputs/stage10_4_1_full --resume

Full: five jobs, 15 targeted cell-regime records (14 previously
noncertified, one already successful and preserved). 25 candidate
audits total, each evaluates three regimes = 75 candidate-regime
checks (15 old replay + 60 new scaled checks). Unified C ledger has
81 rows: 67 retained, up to 14 repaired. After smoke, four jobs,
12 targeted records and 20 candidate audits remain. No LP optimization
and no training epochs. Local run: smoke 0.5 s, remaining full run 6.1 s
(excluding preflight); reserve 10-60 seconds on server for each run,
depending on disk and CPU. Exact re-verification costs roughly the
same as the repair run.

Independently replay the five jobs after full:
    python -u stage10_4_1/run_stage10_4_1.py --verify-only       --out outputs/stage10_4_1_full       > outputs/stage10_4_1_verify.log 2>&1
    tail -n 10 outputs/stage10_4_1_verify.log

Verify-only recomputes all five jobs including all 25 exact candidate
audits, compares the stored evidence and merged JSON ledger/summary,
and hash-verifies the unchanged originals. The retained 67 successes
are not newly re-solved by this stage. unified81.csv is a derived
presentation of unified81.json; the latter is authoritative.
The frozen Stage10.4 source/outputs remain untouched. Failed candidate
certifications are mathematical outcomes, not process errors; a runtime
exception fails loudly, and completed atomic jobs may be resumed. Resume
validates digests, metadata, scaled proof reconstruction and exact
decision arithmetic. Run verify-only for full evidence replay. Never
run two instances with the same output directory; if SIGKILL leaves an
empty adjacent .stage10_4_1.lock, remove only this confirmed stale lock
after checking that the process is dead. No training or new LP solves.

## Results
    zip -r stage10_4_1_full_results.zip outputs/stage10_4_1_full       outputs/stage10_4_1_verify.log

Output manifest locks the script, lock.json and inputs. Raw per-job
JSON contains the original replay, all candidate decisions with exact
rational gap and width bounds, proof hashes, selections and actual
selected scaled signed witness artifacts. unified81.json contains
original and final row objects, action, alpha denominator; CSV gives
the exact rational lower bound and other compact comparison fields.
summary.json contains counts and completion status.

## Local validation
Run against the exact server archive's extracted inputs + the original
TNTP and Stage9D snapshots: smoke passed, full 5/5 jobs, 25/25 candidate
audits, 67 retained + 14 repaired = 81/81 certified. All five verify-only
replays passed. Local results are not a substitute for your server run.
