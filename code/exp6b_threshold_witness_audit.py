#!/usr/bin/env python3
"""
R5: Exact rational endpoint-witness audit for the 46 OD_LINK open pairs across
three illustrative double-exposure avoidance thresholds (0.10, 0.25, 0.50 pp)
-> 46 x 3 = 138 checks. Zero new LP solves; zero training epochs; ~5-15 s.
"""
from __future__ import annotations

import os, sys
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_k] = "1"

import argparse
import csv
import io
import json
import time
import zipfile
from collections import Counter
from fractions import Fraction as F
from pathlib import Path

THRESHOLDS = [
    ("0.10pp", F(1, 10)),
    ("0.25pp", F(1, 4)),
    ("0.50pp", F(1, 2)),
]


def iter_ref_paths(rp):
    """Yield (path_edge_tuple, exact_flow_Fraction) from ref_paths object."""
    if isinstance(rp, dict):
        for v in rp.values():
            if isinstance(v, list):
                for item in v:
                    if isinstance(item, (list, tuple)) and len(item) >= 2:
                        yield tuple(map(int, item[0])), F(int(item[1]))
                    elif isinstance(item, dict):
                        p = item.get("edges", item.get("path"))
                        fl = item.get("flow", item.get("w", item.get("weight")))
                        yield tuple(map(int, p)), F(int(fl))
    elif isinstance(rp, list):
        for item in rp:
            if isinstance(item, dict):
                p = item.get("edges", item.get("path"))
                fl = item.get("flow", item.get("w", item.get("weight")))
                yield tuple(map(int, p)), F(int(fl))
            elif isinstance(item, (list, tuple)):
                if len(item) == 3:
                    # (origin_idx, edges, flow_int) or (edges, flow_int, ...)
                    if isinstance(item[1], (list, tuple)):
                        yield tuple(map(int, item[1])), F(int(item[2]))
                    else:
                        yield tuple(map(int, item[0])), F(int(item[1]))
                elif len(item) == 2:
                    yield tuple(map(int, item[0])), F(int(item[1]))


def load_meue_map(base_dir: Path) -> dict[tuple[str, str], float]:
    out = {}
    for zname in ("stage10_full_results.zip", "stage10_1_full_results.zip"):
        zp = base_dir / zname
        if not zp.exists():
            continue
        with zipfile.ZipFile(zp) as zf:
            for m in sorted(zf.namelist()):
                if not m.lower().endswith(".csv"):
                    continue
                rdr = csv.DictReader(io.StringIO(zf.read(m).decode("utf-8-sig", errors="replace")))
                if {"network", "pair_id", "meue_pp"}.issubset(set(rdr.fieldnames or [])):
                    for r in rdr:
                        out[(r["network"], r["pair_id"])] = float(r["meue_pp"])
                    break
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="R5: 46 x 3 = 138 rational threshold-crossing audit.")
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    parser.add_argument("--data-root", type=Path, default=Path("/mnt/New_research1/Dataset/TransportationNetworks"))
    parser.add_argument("--zip-dir", type=Path, default=Path("."), help="Folder containing stage10*_full_results.zip for MEUE")
    parser.add_argument("--out", type=Path, default=Path("outputs/exp6b_threshold_witness"))
    args = parser.parse_args()

    root = args.repo_root.resolve()
    snap_root = (root / "outputs" / "stage9d_all").resolve()
    sys.path.insert(0, str(root))

    from precision import unrat  # type: ignore
    from primal_witness import verify_exact_rational_witness_od_link  # type: ignore
    from run_stage9d import load_world_cache_9d  # type: ignore

    args.out.mkdir(parents=True, exist_ok=True)
    d1_root = snap_root / "task_d1_markov_privacy"
    files = sorted(d1_root.glob("*/result.json"))
    assert len(files) == 46, f"Expected 46 D1 result.json files, found {len(files)}"

    meue_map = load_meue_map(args.zip_dir)
    worlds = {}
    t0 = time.perf_counter()

    pair_rows = []
    check_rows = []

    for fpath in files:
        d = json.loads(fpath.read_text(encoding="utf-8"))
        net, pid = d["network"], d["pair_id"]
        a, b = int(d["a"]), int(d["b"])
        if net not in worlds:
            worlds[net] = load_world_cache_9d(args.data_root, snap_root, net, "ref", "interior", audit_paths=True)
        W = worlds[net]
        n, z, Q, rp, dsets = W[0], W[1], int(W[7]), W[9], W[10]

        art = d["artifacts"]["od_witness"]
        exact_lower = unrat(d["od_witness"]["exact_lower_pp"])

        # 1. Independently verify full conservation, non-negativity, uniqueness & width via existing verifier
        verify_exact_rational_witness_od_link(
            n, rp, Q, a, b, art, d["od_witness"]["exact_lower_pp"],
            dag_edge_sets=dsets, q_int=z["q"], x_int=z["x"],
        )

        # 2. Compute exact reference co-exposure R_ab(f_ref) on ref_paths (self-check sum(flow)==Q)
        ref_tot = F(0)
        ref_hit = F(0)
        for edges, fl in iter_ref_paths(rp):
            ref_tot += fl
            if a in edges and b in edges:
                ref_hit += fl
        assert ref_tot == F(Q), f"ref_paths total flow {ref_tot} != Q {Q} on {net} {pid}"
        r_ref_exact = F(100) * ref_hit / F(Q)

        # 3. Compute exact witness endpoints R_ab(f_min) and R_ab(f_max)
        def delta_hit_pp(wit_list):
            dh = F(0)
            for _k, path, val in wit_list:
                if a in path and b in path:
                    dh += unrat(val)
            return F(100) * dh / F(Q)

        r_hi_wit = r_ref_exact + delta_hit_pp(art["max_witness"])
        r_lo_wit = r_ref_exact + delta_hit_pp(art["min_witness"])
        assert r_hi_wit - r_lo_wit == exact_lower, (
            f"Endpoint width mismatch on {net} {pid}: {float(r_hi_wit - r_lo_wit)} != {float(exact_lower)}"
        )
        assert F(0) <= r_lo_wit <= r_hi_wit <= F(100)

        lp_lo = float(d["od_link"]["lp_lo_pp"])
        lp_hi = float(d["od_link"]["lp_hi_pp"])
        meue = meue_map.get((net, pid), None)

        pair_rows.append({
            "network": net, "pair_id": pid, "stratum": d["stratum"],
            "r_ref_paths_pp": f"{float(r_ref_exact):.12g}",
            "witness_lo_pp": f"{float(r_lo_wit):.12g}",
            "witness_hi_pp": f"{float(r_hi_wit):.12g}",
            "witness_width_pp": f"{float(exact_lower):.12g}",
            "witness_lo_frac": f"{r_lo_wit.numerator}/{r_lo_wit.denominator}",
            "witness_hi_frac": f"{r_hi_wit.numerator}/{r_hi_wit.denominator}",
            "lp_lo_pp": f"{lp_lo:.12g}",
            "lp_hi_pp": f"{lp_hi:.12g}",
            "max_ep_diff_vs_lp_pp": f"{max(abs(float(r_lo_wit) - lp_lo), abs(float(r_hi_wit) - lp_hi)):.3e}",
            "meue_pp": f"{meue:.12g}" if meue is not None else "",
            "witness_verified": True,
        })

        for th_lbl, tau in THRESHOLDS:
            strict_cross = (r_lo_wit < tau < r_hi_wit)
            inclusive_cross = (r_lo_wit <= tau <= r_hi_wit) and (r_lo_wit < r_hi_wit)
            lp_cross = (lp_lo < float(tau) < lp_hi)
            under_flag = (meue is not None) and (meue < float(tau) < float(r_hi_wit))
            over_flag = (meue is not None) and (float(r_lo_wit) < float(tau) <= meue)
            check_rows.append({
                "network": net, "pair_id": pid, "threshold": th_lbl,
                "witness_lo_pp": f"{float(r_lo_wit):.10g}",
                "witness_hi_pp": f"{float(r_hi_wit):.10g}",
                "meue_pp": f"{meue:.10g}" if meue is not None else "",
                "strict_witness_crossing": strict_cross,
                "inclusive_witness_crossing": inclusive_cross,
                "lp_strict_crossing": lp_cross,
                "meue_potential_under_flagging": under_flag,
                "meue_potential_over_flagging": over_flag,
            })

    for fname, rows in [("r5_witness_endpoints_46.csv", pair_rows), ("r5_threshold_checks_138.csv", check_rows)]:
        with (args.out / fname).open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    summary = {"pairs_verified": len(pair_rows), "checks": len(check_rows), "wall_s": round(time.perf_counter() - t0, 3), "by_threshold": {}}
    for th_lbl, _ in THRESHOLDS:
        sub = [r for r in check_rows if r["threshold"] == th_lbl]
        summary["by_threshold"][th_lbl] = {
            "strict_witness_crossing": sum(r["strict_witness_crossing"] for r in sub),
            "inclusive_witness_crossing": sum(r["inclusive_witness_crossing"] for r in sub),
            "lp_strict_crossing": sum(r["lp_strict_crossing"] for r in sub),
            "potential_under_flagging_vs_meue": sum(r["meue_potential_under_flagging"] for r in sub),
            "potential_over_flagging_vs_meue": sum(r["meue_potential_over_flagging"] for r in sub),
        }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"[DONE] Saved R5 audit to {args.out}")


if __name__ == "__main__":
    main()