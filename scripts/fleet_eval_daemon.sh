#!/usr/bin/env bash
# Continuous Automated Round-Trip `isosyll` WER Eval Daemon.
# Watches an XSR acoustic run directory (hub or local) for new checkpoints, exports to
# xsr.bundle/v1 FP32 -> INT8, synthesizes DEV prompts via pure-Rust `xsr`, scores with
# released `isosyll` v5 ASR, and appends JSONL rows to `/mnt/xbabe3-external/xsr/evals/scoreboard.jsonl`.
set -euo pipefail

XSR_ROOT="${XSR_ROOT:-/home/ubuntu/xsr}"
XSR_DATA="${XSR_DATA:-/mnt/xbabe3-external/xsr}"
PYTHON="${PYTHON:-/home/ubuntu/jsr/.venv/bin/python}"
XSR_BIN="${XSR_BIN:-${XSR_DATA}/cargo-target/release/xsr}"
ISOSYLL_DIR="${ISOSYLL_DIR:-${XSR_DATA}/tools/isosyll}"
RUN_DIR="${1:-${XSR_DATA}/runs/acoustic_s_mr_libri460}"
VOCODER_CKPT="${2:-${XSR_DATA}/runs/vocos_s_libri460/latest.pt}"
CACHE_DIR="${3:-${XSR_DATA}/cache/libri460_v1}"
EVAL_ROOT="${XSR_DATA}/evals"
SCOREBOARD="${EVAL_ROOT}/scoreboard.jsonl"
MAX_UTTS="${MAX_UTTS:-50}"
POLL_SEC="${POLL_SEC:-120}"

mkdir -p "${EVAL_ROOT}" "${ISOSYLL_DIR}"

# Unpack released isosyll v5 binary + model once (to external storage, never /).
if [ ! -x "${ISOSYLL_DIR}/isosyll" ] && [ -f /mnt/xbabe3-external/jsr/v5-dist/isosyll-v5.0.0-x86_64-linux.tar.gz ]; then
  echo "[eval_daemon] Unpacking released isosyll v5.0.0 into ${ISOSYLL_DIR}..."
  tar -xzf /mnt/xbabe3-external/jsr/v5-dist/isosyll-v5.0.0-x86_64-linux.tar.gz -C "${ISOSYLL_DIR}"
fi
if [ ! -d "${ISOSYLL_DIR}/model" ] && [ -f /mnt/xbabe3-external/jsr/v5-dist/isosyll-v5.0.0-model.tar.gz ]; then
  mkdir -p "${ISOSYLL_DIR}/model"
  tar -xzf /mnt/xbabe3-external/jsr/v5-dist/isosyll-v5.0.0-model.tar.gz -C "${ISOSYLL_DIR}/model"
fi

ISOSYLL_BIN="$(find "${ISOSYLL_DIR}" -maxdepth 3 -type f -name 'isosyll' -perm -111 | head -n 1 || true)"
ISOSYLL_MODEL="$(find "${ISOSYLL_DIR}/model" -maxdepth 3 -type f -name 'MANIFEST.json' -printf '%h\n' | head -n 1 || true)"

echo "[eval_daemon] Watching ${RUN_DIR} every ${POLL_SEC}s | isosyll=${ISOSYLL_BIN:-none} model=${ISOSYLL_MODEL:-none}"
LAST_SEEN=""

while true; do
  LATEST_TXT="${RUN_DIR}/latest.txt"
  if [ -f "${LATEST_TXT}" ] && [ -f "${VOCODER_CKPT}" ]; then
    CK_NAME="$(tr -d '[:space:]' < "${LATEST_TXT}")"
    CK_PATH="${RUN_DIR}/${CK_NAME}"
    if [ -n "${CK_NAME}" ] && [ "${CK_NAME}" != "${LAST_SEEN}" ] && [ -f "${CK_PATH}" ]; then
      echo "[eval_daemon] New checkpoint detected: ${CK_PATH}"
      TAG="${CK_NAME%.pt}"
      B_FP32="${EVAL_ROOT}/tmp_fp32_${TAG}"
      B_INT8="${EVAL_ROOT}/tmp_int8_${TAG}"
      rm -rf "${B_FP32}" "${B_INT8}"

      if PYTHONPATH="${XSR_ROOT}/python/xsr" "${PYTHON}" -m xsr.export \
          --acoustic-ckpt "${CK_PATH}" \
          --vocoder-ckpt "${VOCODER_CKPT}" \
          --lexicon "${CACHE_DIR}/lexicon.tsv" \
          --out "${B_FP32}" && \
         "${XSR_BIN}" prepare-int8 --in-dir "${B_FP32}" --out-dir "${B_INT8}"; then
        EXTRA_ASR=()
        if [ -n "${ISOSYLL_BIN}" ] && [ -n "${ISOSYLL_MODEL}" ]; then
          EXTRA_ASR=(--isosyll-bin "${ISOSYLL_BIN}" --isosyll-model "${ISOSYLL_MODEL}")
        fi
        OUT_JSON="${EVAL_ROOT}/eval_${TAG}.json"
        PYTHONPATH="${XSR_ROOT}/python/xsr" "${PYTHON}" -m xsr.eval_tts \
          --bundle "${B_INT8}" \
          --xsr-bin "${XSR_BIN}" \
          --dev-panel "${CACHE_DIR}/dev_panel.json" \
          --max-utts "${MAX_UTTS}" \
          --out-json "${OUT_JSON}" \
          "${EXTRA_ASR[@]}" || true
        if [ -f "${OUT_JSON}" ]; then
          "${PYTHON}" -c "
import json, time
with open('${OUT_JSON}') as fh: d = json.load(fh)
d['ckpt'] = '${CK_NAME}'
d['ts'] = int(time.time())
with open('${SCOREBOARD}', 'a') as out: out.write(json.dumps(d) + '\n')
print('[eval_daemon] SCOREBOARD:', json.dumps(d), flush=True)
"
        fi
        rm -rf "${B_FP32}" "${B_INT8}"
        LAST_SEEN="${CK_NAME}"
      fi
    fi
  fi
  sleep "${POLL_SEC}"
done
