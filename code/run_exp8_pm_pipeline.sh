#!/usr/bin/env bash
set -euo pipefail

export SUMO_HOME="${SUMO_HOME:-/usr/share/sumo}"
WORKDIR="/mnt/New_research1/PathRisk/pathrisk_stage9d"
OUTDIR="${WORKDIR}/outputs/exp8_intas_pm"
MODE="${1:-smoke}"
WORKERS="${2:-6}"

mkdir -p "${OUTDIR}"
cd "${WORKDIR}"

echo "============================================================"
echo "[Exp 8 Option B] Evening-Peak (16:30-17:30) InTAS Validation"
echo "  MODE=${MODE} | WORKERS=${WORKERS} | SUMO_HOME=${SUMO_HOME}"
echo "============================================================"

python -u exp8a_intas_pm_extract.py --mode "${MODE}" --out "${OUTDIR}"
python -u exp8b_intas_pm_audit.py \
  --data "${OUTDIR}/clean_trips_pm_${MODE}.json.gz" \
  --am-data "${WORKDIR}/outputs/exp7_intas/clean_trips_full.json.gz" \
  --out "${OUTDIR}" \
  --mode "${MODE}" \
  --grids 1500 1000 \
  --workers "${WORKERS}"

if [ "${MODE}" = "full" ]; then
  rm -f "${WORKDIR}/pathrisk_exp8_pm_results.zip"
  zip -j "${WORKDIR}/pathrisk_exp8_pm_results.zip" \
    "${OUTDIR}/summary_pm_full.json" \
    "${OUTDIR}/exp8b_pm_summary_full.json" \
    "${OUTDIR}/exp8b_pm_intas_audit_full.csv"
  ls -lh "${WORKDIR}/pathrisk_exp8_pm_results.zip"
  echo "[PACKAGED] Upload ${WORKDIR}/pathrisk_exp8_pm_results.zip back to chat."
fi
