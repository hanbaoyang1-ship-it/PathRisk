# PathRisk Stage 10.4 — independent scope and actual-equilibrium audit

Version 10.4.0. This is an additive audit package, not a training experiment.
It does not overwrite any Stage 9D / 10 / 10.1 / 10.2 / 10.3.1 result.
The frozen cohort and exact certificates are in reference.json. The old Stage
9E product witness checker is included as legacy_lower.py; its numerical
proposal routine is NOT called by Stage 10.4.

## 1. Installation

Unzip this archive in the existing project directory so that
stage10_4/run_stage10_4.py is adjacent to (not replacing) the old root modules.

    cd /mnt/New_research1/PathRisk/pathrisk_stage9d
    conda activate traffic_rl_clean
    unzip -n pathrisk_stage10_4.zip
    python -u stage10_4/run_stage10_4.py --selftest

Dependencies are the existing Stage9D environment (Python, NumPy, SciPy);
no new package installation, GPU, or training epochs. Single worker by
design; every called numerical HiGHS solve uses one thread. Defaults:
raw dataset /mnt/New_research1/Dataset/TransportationNetworks;
frozen Stage9D outputs ./outputs/stage9d_all. Use --data-root and
--snapshot-root only if these directories moved; same file hashes required.

Preflight checks SHA256 of source modules, TNTP inputs, Stage9D manifest,
all five snapshot/metadata/reference path sets, and D1/D2 result files
underlying the archived cohort. The embedded Stage9E proof is independently
replayed; the Stage9E outputs directory itself is not required.
A mismatch stops the run; do not bypass the check simply to obtain a result.
Stage10.4 should run in the original project, not a reconstructed clone
whose source or data differ from the archived experiments.

## 2. Run and resume

    python -u stage10_4/run_stage10_4.py --mode smoke --workers 1 \
        --out outputs/stage10_4_full --resume

Smoke is 3 execution jobs / 5 records: A one real network, B one old closed
control, C one real archived witness replayed under R2/R3/R4. Execution
must be completed for all three jobs, with no errors or hard timeout.
A mathematically unfavorable status is NOT a software crash.

    nohup python -u stage10_4/run_stage10_4.py --mode full --workers 1 \
        --out outputs/stage10_4_full --resume \
        > outputs/stage10_4_full.log 2>&1 &
    tail -f outputs/stage10_4_full.log

Full totals: 45 subprocess jobs / 99 evaluation records, no training.
When reusing the same out dir from smoke: 42 further jobs / 94 new records.
A = 5, B = 13, C = 27 jobs / 81 evaluations (shared exact checks).
Default per LP time limit 90 s; per subprocess hard limit 900 s. Worst-case
sum of job time limits ~11.25 h plus setup/output I/O. For planning reserve
5–15 min on your server, subject to actual network and LP timings; smoke is
expected to take seconds to a few minutes. Local host smoke took about 10 s
on the three small SiouxFalls jobs, excluding hash preflight. It is NOT a
runtime guarantee for the large networks. Use the full log for real rates.
If timeouts need larger limits, choose a NEW output dir: immutable manifest
prevents resuming with changed settings or code. Resume retries failed
jobs and reuses completed jobs; run with the same output path, code and options.
Do not run concurrent instances on one output path. An atomic sibling
*.stage10_4.lock directory is created; after a confirmed dead process (e.g.
SIGKILL), remove only that empty lock directory, never results.

## 3. Scientific design

A — outer possible-shortest support audit on all five nominal reference
networks. Use legal full-network arcs (centroid restriction, no return to
origin), positive cost intervals and integer Dijkstra. Each shortest route
prefix is shortest; outward intervals create a superset of possible shortest
arcs and reachable positive-link paths. If all potentially shortest usable
arcs are in the old full DAG, shortest positive-link support coverage is
proved. Missing possible arcs => unresolved, not proof that a true shortest
path was missing. OD without a possible positive-link shortest path and
reference gap are separately reported. Completeness refers to nominal
shortest paths only, NOT all near-equilibrium paths.

B — all 13 previously closed controls on SiouxFalls, fixed quantized OD
and exact aggregate link counts. Physical node × 4 exposure masks × origin
allows all simple paths and may admit walks/circulations. This LP is ONLY
an outer relaxation. Integer dual multipliers plus worst residual times
the known total link/exit masses give valid exact upper bounds even when LP
duals have numeric residual. Risk width is bounded by 100 pp. If the outer
upper exceeds threshold, a bounded deterministic DFS explores simple paths
and explicitly retains the original feasible path decomposition. Exact
rational path witnesses are checked against nonnegative flow, fixed OD/link,
origin legality and simple vertices. A strictly positive certified width
above 1e-5 pp proves open. A full-pool dual is an upper bound ONLY if
every origin DFS exhausts its stack; truncated pool can only give a lower
bound. Result otherwise unresolved. No near-UE shortest-only restriction is
imposed in this B audit; the set is deliberately broader. Closure on it
implies closure on any of its subsets.

C — frozen 9 previous D2 cases × 3 sensor modes × 3 UE regimes = 81 records.
Use archived exact lower witnesses (15 product_R2, 6 product_R0, 6 path_R0).
R0 path witness is for OD/link only. Product perturbations replay all
original constraints, conservative nonnegativity floors, automaton and
fixed OD, and exact risk gains. Changed links and Markov-derived true
reference turn/window counts are checked against EXACT relative noise
bounds. No inference from a frozen-cost feasible witness alone.

For each of the two witnessed worlds, aggregate flow is reconstructed in
exact rational quantized units. Actual BPR costs are recomputed on every
physical link at that world's flow, with parsed finite IEEE parameters
treated as exact values. Integer powers are exact. Noninteger exponents
use Decimal precision 60, outward directed rational conversions and
outward neighbors of correctly rounded ln and exp. Final integer cost
bounds are at 10^12 scale. Full legal-network shortest paths, TSTT and
SPTT get outward bounds, producing an exact enclosure for relative gap
(TSTT-SPTT)/TSTT. Both worlds must satisfy upper gap <= 1e-4 and strict
sensor/link noise, and the exact old width must exceed 1e-5 pp. OD stays
fixed even in R4 (valid subset of the allowed OD noise). No new witness is
optimized. Therefore this is a *sufficient existence* test; witness failure
does not prove all witnesses fail. Results of the three regimes are
correlated replays, not independent observations. A negative result is
informative, but not a closure certificate. No count of surviving rows
should be extrapolated to the 150-pair study.

Numerically unresolved and algorithmically unresolved are separate from
execution errors. Nonpositive or unsupported exponent >32 is not
certified. All mathematical thresholds refer to the exact rational
bounds, not displayed floating approximations.

## 4. Deliverables to upload after execution

    cd /mnt/New_research1/PathRisk/pathrisk_stage9d
    zip -r stage10_4_full_results.zip outputs/stage10_4_full outputs/stage10_4_full.log

raw/: individual job results incl. exact bounds and artifact/check details;
logs/: worker traces; manifest.json: immutable cohort/limits/code hashes;
summary.json and summary.csv: status inventory. Keep all files, not only
the CSV, including failures. On an exception the worker records a
traceback and the parent continues; nonzero exit if a selected job failed.
Do not treat unresolved as closed or exclude failed cases.

## 5. Local QA

Selftest includes exact 50 pp merge/split oracle, a unique-path zero-width
oracle, incomplete DFS status, missing shortest-support arc, feasible
non-equilibrium gap failure, noninteger power enclosures, unsupported
exponent handling, and an exact archived-path witness replay.
Run the server selftest and real smoke before full, even if local tests
passed. The audit is not an assertion that the complete research method
is free of all possible flaws. No new optimization of genuinely nonlinear
equilibrium-feasible paths is attempted.


Final local full run (Windows, same verified TNTP and Stage9D snapshot hashes): 45/45 jobs, 99/99 records, 205.2 seconds wall excluding preflight, no execution errors. A: 5 complete support; B: 13 closed; C: 67 certified open at actual gap, 4 unresolved strict noise, 10 archived-witness actual gap failures. This is a local QA run, not your server's independent reproduction. Do not combine the 81 correlated replay records as independent trials.
