#!/usr/bin/env bash
# Export the latest trained Acoustic + Vocoder checkpoints -> INT8 xsr.bundle/v1
# and optionally sync to xbabe4 (Apple M3 Ultra) so `ops/personal/launch-speak.sh` uses fresh weights!
set -euo pipefail

XSR_ROOT="${XSR_ROOT:-/home/ubuntu/xsr}"
XSR_DATA="${XSR_DATA:-/mnt/xbabe3-external/xsr}"
PYTHON="${PYTHON:-/home/ubuntu/jsr/.venv/bin/python}"
XSR_BIN="${XSR_BIN:-${XSR_DATA}/cargo-target/release/xsr}"

AC_CKPT="${1:-${XSR_DATA}/runs/acoustic_s_mr_stage3b_qat_libri960_v1/best_release.pt}"
if [ ! -f "${AC_CKPT}" ]; then
  AC_CKPT="${XSR_DATA}/runs/stage3a_archive/stage3a_best_500.pt"
fi
VOC_CKPT="${2:-${XSR_DATA}/runs/vocos_m_la2_libri460_v1/latest.pt}"
LEXICON="${3:-${XSR_DATA}/cache/libri960_v1/lexicon.tsv}"

OUT_FP32="${XSR_DATA}/bundles/latest_fp32"
OUT_INT8="${XSR_DATA}/bundles/latest_int8"
rm -rf "${OUT_FP32}" "${OUT_INT8}"

echo "[pull-bundle] Exporting AC=${AC_CKPT} + VOC=${VOC_CKPT} -> INT8..."
PYTHONPATH="${XSR_ROOT}/python/xsr" "${PYTHON}" -m xsr.export \
  --acoustic-ckpt "${AC_CKPT}" \
  --vocoder-ckpt "${VOC_CKPT}" \
  --lexicon "${LEXICON}" \
  --out "${OUT_FP32}"

"${XSR_BIN}" prepare-int8 --in "${OUT_FP32}" --out "${OUT_INT8}"
"${XSR_BIN}" verify --model "${OUT_INT8}"

if [[ "${SYNC_XBABE4:-1}" == "1" ]]; then
  echo "[pull-bundle] Syncing latest_int8 bundle -> xbabe4:~/xsr-work/bundles/latest_int8 ..."
  ssh xbabe4 "mkdir -p ~/xsr-work/bundles/latest_int8"
  rsync -a --delete "${OUT_INT8}/" xbabe4:~/xsr-work/bundles/latest_int8/
fi
echo "[pull-bundle] DONE! Launch TUI with: ${XSR_ROOT}/ops/personal/launch-speak.sh"
