import hashlib, pathlib, zipfile

TARGETS = {
    "stage10_2_full_results.zip": [
        "outputs/stage10_2/summary/summary.json",
        "outputs/stage10_2/summary/cg_timer_corrected.csv",
        "outputs/stage10_2_full.log",
    ],
    "stage10_3_1_full_results.zip": [
        "outputs/stage10_3_1/summary/summary.json",
        "outputs/stage10_3_1/summary/tasks.csv",
        "outputs/stage10_3_1/summary/unified150.csv",
        "outputs/stage10_3_1/prep_attempts.json",
        "outputs/stage10_3_1/prep_winnipeg.json",
        "outputs/stage10_3_1/snapshots/gap_1e5_fixed/Winnipeg/interior/meta.json",
        "outputs/stage10_3_1/raw/A01__exact_counterexample.json",
        "outputs/stage10_3_1_full.log",
    ],
    "stage10_4_full_results.zip": [
        "outputs/stage10_4_full/summary.json",
        "outputs/stage10_4_full/summary.csv",
        "outputs/stage10_4_full.log",
    ],
    "stage10_4_1_full_results.zip": [
        "outputs/stage10_4_1_full/summary.json",
        "outputs/stage10_4_1_full/unified81.csv",
        "outputs/stage10_4_1_verify.log",
    ],
    "stage9e_full_results.zip": [
        "outputs/stage9e_full/summary.json",
        "outputs/stage9e_full/verification.json",
        "outputs/stage9e_full/summary.csv",
    ],
    "stage9e_tail_results.zip": [
        "outputs/stage9e_tail/summary.json",
        "outputs/stage9e_tail/verification.json",
        "outputs/stage9e_tail/summary.csv",
    ],
}

out = ["# PathRisk Core Results Digest\n"]
for zname, members in TARGETS.items():
    zpath = pathlib.Path(zname)
    if not zpath.exists():
        out.append(f"## MISSING: {zname}\n")
        continue
    sha = hashlib.sha256(zpath.read_bytes()).hexdigest()
    out.append(f"## {zname} (sha256={sha})\n")
    with zipfile.ZipFile(zpath) as zf:
        for m in members:
            text = zf.read(m).decode("utf-8", errors="replace")
            out.append(f"### {m}\n```text\n{text.rstrip()}\n```\n")

# 若同目录存在独立的 stage10_3_1_verify.log 则自动附入
vlog = pathlib.Path("stage10_3_1_verify.log")
if vlog.exists():
    out.append(f"## stage10_3_1_verify.log\n```text\n{vlog.read_text(encoding='utf-8', errors='replace').rstrip()}\n```\n")

pathlib.Path("pathrisk_audit_digest.md").write_text("\n".join(out), encoding="utf-8")
print("Done -> pathrisk_audit_digest.md")