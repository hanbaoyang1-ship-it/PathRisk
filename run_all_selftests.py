#!/usr/bin/env python3
"""Run all PathRisk synthetic self-tests and verify internal SHA-256 contracts."""
import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CODE = ROOT / "code"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_contracts() -> None:
    print("=== 1. Internal SHA-256 Source Contract Check ===")
    passed, mismatches = 0, []

    def check_map(label: str, base: Path, mapping: dict) -> None:
        nonlocal passed
        for fn, expected in mapping.items():
            p = base / fn
            if not p.exists():
                mismatches.append((label, fn, "MISSING"))
            elif sha256_file(p) == expected:
                passed += 1
            else:
                mismatches.append((label, fn, f"DIFF ({sha256_file(p)[:12]} != {expected[:12]})"))

    def load_j(rel: str) -> dict:
        return json.loads((CODE / rel).read_text(encoding="utf-8-sig"))

    r101 = load_j("stage10_1/reference.json")
    check_map("10.1->10", CODE / "stage10", r101["stage10_code_sha256"])
    check_map("10.1->10", CODE / "stage10", {"targets.json": r101["stage10_targets_sha256"]})

    r102 = load_j("stage10_2/reference.json")
    check_map("10.2->10.1", CODE / "stage10_1", r102["stage10_1_code_sha256"])
    check_map("10.2->10.1", CODE / "stage10_1", {"reference.json": r102["stage10_1_reference_sha256"]})

    r104 = load_j("stage10_4/reference.json")
    check_map("10.4->9d", CODE, r104["source_sha256"])
    check_map("10.4->9d", CODE, {"stage9d_targets.json": r104["stage9d_inputs"]["stage9d_targets.json"]})

    l1041 = load_j("stage10_4_1/lock.json")
    check_map("10.4.1->10.4", CODE / "stage10_4", l1041["stage104_code_sha256"])
    check_map("10.4.1->10.4", CODE / "stage10_4", {"reference.json": l1041["stage104_reference_sha256"]})

    r105 = load_j("stage10_5/reference.json")
    check_map("10.5->9d", CODE, r105["source_sha256"])
    check_map("10.5->10.4", CODE / "stage10_4", r105["stage104_sha256"])

    print(f"Contract hashes matched: {passed} | mismatches: {len(mismatches)}")
    for item in mismatches:
        print("  [NOTE]", item)


def run_selftests() -> int:
    print("\n=== 2. Running Synthetic Self-Tests ===")
    has_highspy = importlib.util.find_spec("highspy") is not None
    has_resource = importlib.util.find_spec("resource") is not None
    suite = [
        ("Stage 9D", [sys.executable, "selftest_stage9d.py"], False, True),
        ("Stage 9E", [sys.executable, "stage9e_certified_lower.py", "--selftest"], False, True),
        ("Stage 10", [sys.executable, "stage10/selftest.py"], False, False),
        ("Stage 10.1", [sys.executable, "stage10_1/selftest.py"], True, False),
        ("Stage 10.2", [sys.executable, "stage10_2/selftest.py"], True, False),
        ("Stage 10.3.1", [sys.executable, "stage10_3/run_stage10_3.py", "--selftest"], False, False),
        ("Stage 10.4", [sys.executable, "stage10_4/run_stage10_4.py", "--selftest"], False, False),
        ("Stage 10.5", [sys.executable, "stage10_5/run_stage10_5.py", "--selftest"], False, False),
    ]
    failed = 0
    for name, cmd, needs_highspy, needs_resource in suite:
        if needs_highspy and not has_highspy:
            print(f"  [{name:12s}] SKIP (install highspy==1.11.0 to run)")
            continue
        if needs_resource and not has_resource:
            print(f"  [{name:12s}] SKIP (POSIX 'resource' module required; runs on Linux/WSL)")
            continue
        proc = subprocess.run(cmd, cwd=CODE, capture_output=True, text=True)
        status = "PASS" if proc.returncode == 0 else "FAIL"
        out_tail = (proc.stdout.strip().splitlines() or [""])[-1]
        print(f"  [{name:12s}] {status} | {out_tail}")
        if proc.returncode != 0:
            failed += 1
            print(proc.stderr.strip())
    return failed


if __name__ == "__main__":
    check_contracts()
    sys.exit(run_selftests())
