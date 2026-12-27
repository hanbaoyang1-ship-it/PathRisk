#!/usr/bin/env python3
"""
R1 (Exp 6): Independent exact rational two-world witness certification for the
6 sensor-dependent cells from Exp 4 under STRICTLY FIXED OD demands (delta_q=0)
and link flows (delta_x=0), relaxing ONLY local sensor tolerances (0.5%, 1%, 2%).

Zero training epochs; single-threaded; independent exact Fraction verification
against exact rational reference sensor counts (pattern_value) and actual BPR gap.
"""
from __future__ import annotations

import os, sys
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_k] = "1"

import argparse
import csv
import json
import time
from collections import Counter, defaultdict
from fractions import Fraction as F
from pathlib import Path

THRESH = F(1, 100000)  # 1e-5 pp
NOISE_STRS = ("0.005", "0.01", "0.02")


def load_exp4_lookup(exp4_csv: Path) -> dict[tuple[str, str, str, str], dict]:
    out = {}
    if not exp4_csv.exists():
        return out
    with exp4_csv.open("r", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            dw_s = f"{float(r['delta_sensor']):g}"
            out[(r["network"], r["pair_id"], r["mode"], dw_s)] = {
                "lp_width_pp": float(r["lp_width_pp"]),
                "cert_upper_pp": float(r["cert_upper_pp"]),
            }
    return out


def build_fixed_x_sensor_problem(make_problem, symmetric_margins, exact_markov, n, z, a, b, mode, patterns, dw_float):
    """Build exact product-DAG problem with strictly fixed (q, x) and sensor-only margin."""
    prob = make_problem(n, z, a, b, mode, patterns=patterns, noise=False)
    for k, (lo, hi) in prob.bounds.items():
        if k[0] in ("link", "od", "state"):
            assert lo == F(0) and hi == F(0), f"Expected strict zero bound on {k}, got {(lo, hi)}"
    tlo, thi, wlo, whi = exact_markov(n, z["q"], z["oo"], z["ee"], z["w"], patterns)
    if mode == "anon_turn":
        for t in sorted(tlo):
            if tlo[t] == 0 and thi[t] == 0:
                prob.bounds[("turn", *map(int, t))] = (F(0), F(0))
            else:
                prob.bounds[("turn", *map(int, t))] = symmetric_margins(tlo[t], thi[t], dw_float)
    elif mode == "win32":
        for j in range(len(patterns)):
            if wlo[j] == 0 and whi[j] == 0:
                prob.bounds[("win", j)] = (F(0), F(0))
            else:
                prob.bounds[("win", j)] = symmetric_margins(wlo[j], whi[j], dw_float)
    else:
        raise ValueError(f"Unsupported mode for Exp 6: {mode}")
    return prob


def verify_and_tighten_single_witness(
    exact_check, pattern_value, rat, unrat, n, z, patterns, prob_target, wit, dw_exact: F, flows, incoming
):
    """Independently verify nonnegativity, exact fixed (q,x), conservation, zero-sensor
    invariance, and exact rational relative sensor band <= dw_exact (scaling down if needed)."""
    cmap = {c[0]: c for c in prob_target.cols}

    def inspect(cur_wit):
        gain = exact_check(prob_target, cur_wit)
        sums = defaultdict(F)
        for key_raw, val_raw in cur_wit:
            key = tuple(key_raw)
            v = unrat(val_raw)
            _, base, terms, _ = cmap[key]
            assert base + v >= 0, "Negative arc mass"
            for k, coef in terms:
                sums[k] += coef * v
        fixed_q = all(v == 0 for k, v in sums.items() if k[0] == "od")
        fixed_x = all(v == 0 for k, v in sums.items() if k[0] == "link")
        state_ok = all(v == 0 for k, v in sums.items() if k[0] == "state")
        assert fixed_q and fixed_x and state_ok, f"Conservation/fixed-(q,x) failure: {(fixed_q, fixed_x, state_ok)}"

        max_ratio = F(0)
        zero_viol = False
        changed_sensors = 0
        for k, v in sums.items():
            if v == 0 or k[0] not in ("turn", "win"):
                continue
            changed_sensors += 1
            pat = tuple(k[1:]) if k[0] == "turn" else patterns[k[1]]
            ref = pattern_value(n, z, pat, flows, incoming)
            if ref == 0:
                zero_viol = True
            else:
                max_ratio = max(max_ratio, abs(v) / ref)
        return gain, max_ratio, zero_viol, fixed_q, fixed_x, changed_sensors

    gain, max_ratio, zero_viol, fixed_q, fixed_x, chg = inspect(wit)
    if zero_viol:
        return None, F(0), max_ratio, fixed_q, fixed_x, False, False, chg
    if max_ratio > dw_exact:
        alpha = dw_exact / max_ratio
        wit = [[k, rat(unrat(v) * alpha)] for k, v in wit]
        gain, max_ratio, zero_viol, fixed_q, fixed_x, chg = inspect(wit)
    band_ok = (not zero_viol) and (max_ratio <= dw_exact)
    return wit, gain, max_ratio, fixed_q, fixed_x, (not zero_viol), band_ok, chg


def main() -> None:
    parser = argparse.ArgumentParser(description="R1 (Exp 6): Fixed-link sensor-noise rational witness certification.")
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    parser.add_argument("--data-root", type=Path, default=Path("/mnt/New_research1/Dataset/TransportationNetworks"))
    parser.add_argument("--exp4-csv", type=Path, default=Path("outputs/exp4_sensor_only_fixed_x/sensor_only_fixed_x_full.csv"))
    parser.add_argument("--mode", choices=["smoke", "min6", "full18"], default="smoke")
    parser.add_argument("--lp-time", type=float, default=120.0)
    parser.add_argument("--max-support", type=int, default=3000)
    parser.add_argument("--out", type=Path, default=Path("outputs/exp6_fixed_x_rational_witness"))
    args = parser.parse_args()

    root = args.repo_root.resolve()
    snap_root = (root / "outputs" / "stage9d_all").resolve()
    sys.path.insert(0, str(root))
    sys.path.insert(0, str(root / "stage10_4"))

    import run_stage10_4 as old  # type: ignore
    from geometry import global_gap  # type: ignore
    from noise_audit import pattern_value  # type: ignore
    from precision import rat, unrat  # type: ignore
    from stage9d_core import exact_markov_turns_and_windows  # type: ignore
    from stage9e_certified_lower import (  # type: ignore
        exact_check,
        find_witness,
        make_problem,
        symmetric_margins,
    )

    args.out.mkdir(parents=True, exist_ok=True)
    wit_dir = args.out / "witnesses"
    wit_dir.mkdir(parents=True, exist_ok=True)

    exp4_ref = load_exp4_lookup(args.exp4_csv)
    cells = [
        c for c in old.REF["cells"]
        if c["mode"] in ("anon_turn", "win32") and c["proof_kind"] == "product_R2" and c["pair_id"] != "s000"
    ]
    if args.mode == "smoke":
        cells = [c for c in cells if c["network"] == "Anaheim" and c["pair_id"] == "s025"]
    noise_plan = ["0.005"] if args.mode in ("smoke", "min6") else list(NOISE_STRS)

    print(
        f"[PLAN] mode={args.mode} | base_cells={len(cells)} | independent_noises={noise_plan} "
        f"| lp_time={args.lp_time}s | 0 training epochs",
        flush=True,
    )
    t_all = time.perf_counter()
    worlds = {}
    gap_cache = {}
    flow_cache = {}
    rows = []

    def eval_and_record(c, dw_str: str, pos_wit, neg_wit, elapsed_s: float, inherited_from: str, raw_attempts):
        net, pid, mode = c["network"], c["pair_id"], c["mode"]
        a, b = int(c["a"]), int(c["b"])
        patterns = tuple(tuple(map(int, p)) for p in c["patterns"]) if mode == "win32" else ()
        W = worlds[net]
        n, z = W[0], W[1]
        flows, incoming = flow_cache[net]
        dw_exact = F(dw_str)

        prob_target = build_fixed_x_sensor_problem(
            make_problem, symmetric_margins, exact_markov_turns_and_windows,
            n, z, a, b, mode, patterns, float(dw_exact),
        )
        p_w, p_g, p_r, p_fq, p_fx, p_z0, p_bok, _ = verify_and_tighten_single_witness(
            exact_check, pattern_value, rat, unrat, n, z, patterns, prob_target, pos_wit, dw_exact, flows, incoming
        )
        n_w, n_g, n_r, n_fq, n_fx, n_z0, n_bok, _ = verify_and_tighten_single_witness(
            exact_check, pattern_value, rat, unrat, n, z, patterns, prob_target, neg_wit, dw_exact, flows, incoming
        )

        verified = bool(p_w is not None and n_w is not None and p_fq and n_fq and p_fx and n_fx and p_z0 and n_z0 and p_bok and n_bok)
        lower = abs(p_g - n_g) if verified else F(0)
        if verified and p_g < n_g:
            p_w, n_w = n_w, p_w

        e4 = exp4_ref.get((net, pid, mode, f"{float(dw_exact):g}"), {})
        cert_u = e4.get("cert_upper_pp", "")
        lp_w = e4.get("lp_width_pp", "")
        l_le_u = (float(lower) <= float(cert_u) + 1e-15) if (verified and cert_u != "") else ""

        if verified and lower > THRESH:
            cls = "certified_open"
        elif verified and lower > F(0):
            cls = "certified_nonzero_subthreshold"
        else:
            cls = "unresolved"

        wit_file = ""
        if verified and lower > F(0):
            wpath = wit_dir / f"{net}__{pid}__{mode}__dw{dw_str.replace('.', 'p')}.json"
            wpath.write_text(json.dumps({
                "network": net, "pair_id": pid, "observation_mode": mode, "noise_level": dw_str,
                "path_domain": "frozen_origin_dag_product_flow",
                "inherited_from_noise": inherited_from,
                "exact_lower_pp": rat(lower), "max_sensor_ratio": rat(max(p_r, n_r)),
                "gap_upper": gap_cache[net]["gap_upper"],
                "positive_witness": p_w, "negative_witness": n_w,
                "attempts": raw_attempts,
            }, indent=2), encoding="utf-8")
            wit_file = str(wpath.relative_to(args.out))

        row = {
            "network": net,
            "pair_id": pid,
            "observation_mode": mode,
            "noise_level": dw_str,
            "path_domain": "frozen_origin_dag_product_flow",
            "fixed_q": bool(p_fq and n_fq),
            "fixed_x": bool(p_fx and n_fx),
            "sensor_band_verified": bool(p_bok and n_bok),
            "zero_sensor_constraints_verified": bool(p_z0 and n_z0),
            "gap_upper": f"{float(unrat(gap_cache[net]['gap_upper'])):.6e}",
            "witness_verified": verified and (lower > F(0)),
            "certified_lower_pp": f"{float(lower):.12g}",
            "exact_lower_frac": f"{lower.numerator}/{lower.denominator}",
            "certified_upper_pp": f"{cert_u:.12g}" if cert_u != "" else "",
            "exp4_lp_width_pp": f"{lp_w:.12g}" if lp_w != "" else "",
            "L_le_U": l_le_u,
            "max_sensor_ratio": f"{float(max(p_r, n_r)):.10g}",
            "classification": cls,
            "inherited_from_noise": inherited_from,
            "runtime_s": round(elapsed_s, 3),
            "witness_path": wit_file,
        }
        rows.append(row)
        tag = f"inherited<-{inherited_from}" if inherited_from else "independent"
        print(
            f"  {net:10s} {pid} {mode:9s} dw={dw_str:5s} ({tag:16s}) | {cls:14s} "
            f"| L={float(lower):.6g} <= U={cert_u if cert_u=='' else f'{cert_u:.6g}'} "
            f"| max_r={float(max(p_r, n_r)):.5f} | {elapsed_s:.2f}s",
            flush=True,
        )
        return p_w, n_w, cls

    for c in cells:
        net, pid, mode = c["network"], c["pair_id"], c["mode"]
        a, b = int(c["a"]), int(c["b"])
        patterns = tuple(tuple(map(int, p)) for p in c["patterns"]) if mode == "win32" else ()
        if net not in worlds:
            W = old.load_world_cache_9d(args.data_root, snap_root, net, "ref", "interior", audit_paths=True)
            worlds[net] = W
            n, z = W[0], W[1]
            xp = tuple(F(int(v)) for v in z["x"])
            gap_cache[net] = global_gap(n, z["q"], xp)
            flows = [{} for _ in range(n.nr)]
            incoming = [defaultdict(int) for _ in range(n.nr)]
            for k, e, fl in zip(z["oo"].tolist(), z["ee"].tolist(), z["w"].tolist()):
                if fl > 0:
                    flows[int(k)][int(e)] = int(fl)
                    incoming[int(k)][int(n.v[e])] += int(fl)
            flow_cache[net] = (flows, incoming)

        W = worlds[net]
        n, z = W[0], W[1]
        base_005 = None

        for dw_str in noise_plan:
            dw_f = float(dw_str)
            e4 = exp4_ref.get((net, pid, mode, f"{dw_f:g}"), {})
            lp_hint = e4.get("lp_width_pp", 0.001)
            t0 = time.perf_counter()
            # Use 0.995 * dw inside LP proposal so rationalized witness stays strictly inside exact dw band
            prob_search = build_fixed_x_sensor_problem(
                make_problem, symmetric_margins, exact_markov_turns_and_windows,
                n, z, a, b, mode, patterns, dw_f * 0.995,
            )
            fw = find_witness(prob_search, lp_hint, lp_time=args.lp_time, max_support=args.max_support)
            elapsed = time.perf_counter() - t0
            p_w, n_w, cls = eval_and_record(
                c, dw_str, fw["positive_witness"], fw["negative_witness"], elapsed, "", fw["attempts"]
            )
            if dw_str == "0.005" and cls == "certified_open":
                base_005 = (p_w, n_w)

        # In min6 mode, explicitly re-verify the exact 0.5% witness on the nested 1% and 2% domains
        if args.mode == "min6" and base_005 is not None:
            for inh_dw in ("0.01", "0.02"):
                t1 = time.perf_counter()
                eval_and_record(c, inh_dw, base_005[0], base_005[1], time.perf_counter() - t1, "0.005", [])

    out_csv = args.out / f"exp6_fixed_x_witness_{args.mode}.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    by_noise = {}
    for r in rows:
        by_noise.setdefault(r["noise_level"], Counter())[r["classification"]] += 1

    summary = {
        "mode": args.mode,
        "total_rows": len(rows),
        "independent_rows": sum(1 for r in rows if not r["inherited_from_noise"]),
        "inherited_rows": sum(1 for r in rows if r["inherited_from_noise"]),
        "all_L_le_U": all(r["L_le_U"] is True for r in rows if r["witness_verified"]),
        "counts_by_noise": {k: dict(v) for k, v in sorted(by_noise.items())},
        "wall_s": round(time.perf_counter() - t_all, 3),
    }
    (args.out / f"summary_{args.mode}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    print(f"[DONE] Saved Exp 6 results to {args.out}", flush=True)


if __name__ == "__main__":
    main()