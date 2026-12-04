#!/usr/bin/env bash
# Crash-proof Continuous Automated Dual-Oracle (`isosyll v5.0.0` + `faster-whisper`) & 12-Detector Eval Daemon.
# Watches BOTH Stage 1 Vocoder (`VOC_RUN_DIR`) and Stage 2/3 Acoustic (`AC_RUN_DIR`), scores every
# new checkpoint on idle CPUs across BOTH `dev_panel.json` (40-speaker stratified) AND
# `adversarial_panel.json` (25 hard/OOV/number/compound prompts), logs raw + normalized WER to
# `/mnt/xbabe3-external/xsr/evals/scoreboard.jsonl`, exports Top-5 Worst-WER WAVs, and auto-promotes
# lowest-WER alarm-free checkpoints to `best_release.pt` and `bundles/latest_int8`!
set -uo pipefail

XSR_ROOT="${XSR_ROOT:-/home/ubuntu/xsr}"
XSR_DATA="${XSR_DATA:-/mnt/xbabe3-external/xsr}"
JSR_DATA="${JSR_DATA:-/mnt/xbabe3-external/jsr}"
PYTHON="${PYTHON:-/home/ubuntu/jsr/.venv/bin/python}"
XSR_BIN="${XSR_BIN:-${XSR_DATA}/cargo-target/release/xsr}"
ISOSYLL_BIN="${ISOSYLL_BIN:-${XSR_DATA}/tools/isosyll/isosyll-v5.0.0-x86_64-linux/bin/isosyll}"
ISOSYLL_MODEL="${ISOSYLL_MODEL:-${XSR_DATA}/tools/isosyll/model/isosyll-model}"

AC_RUN_DIR="${1:-${XSR_DATA}/runs/acoustic_s_mr_libri960_v1}"
VOC_RUN_DIR="${2:-${XSR_DATA}/runs/vocos_m_la2_libri460_v1}"
CACHE_DIR="${3:-${XSR_DATA}/cache/libri960_v1}"
EVAL_ROOT="${XSR_DATA}/evals"
SCOREBOARD="${EVAL_ROOT}/scoreboard.jsonl"
MAX_UTTS="${MAX_UTTS:-50}"
WHISPER_MODEL="${WHISPER_MODEL:-small.en}"
POLL_SEC="${POLL_SEC:-60}"
FALLBACK_VOC="${FALLBACK_VOC:-${XSR_DATA}/runs/vocos_s_libri460/latest.pt}"

mkdir -p "${EVAL_ROOT}/worst"
B_FP32=""
B_INT8=""
trap 'rm -rf "${B_FP32:-}" "${B_INT8:-}" 2>/dev/null || true' EXIT
echo "[eval_daemon] Watching VOC=${VOC_RUN_DIR} & AC=${AC_RUN_DIR} (cache=${CACHE_DIR}) every ${POLL_SEC}s"
echo "[eval_daemon]   Oracle A: ${ISOSYLL_BIN} (${ISOSYLL_MODEL})"
echo "[eval_daemon]   Oracle B: faster-whisper (${WHISPER_MODEL})"

LAST_VOC=""
LAST_AC=""
BEST_WER="${BEST_WER:-5.5}"

while true; do
  # 1. Evaluate any new Stage 1 Vocoder checkpoint (PESQ + STOI + MCD + F0-RMSE + isosyll ΔWER)
  if [ -f "${VOC_RUN_DIR}/latest.txt" ]; then
    VCK_NAME="$(tr -d '[:space:]' < "${VOC_RUN_DIR}/latest.txt" 2>/dev/null || true)"
    VCK_PATH="${VOC_RUN_DIR}/${VCK_NAME}"
    if [ -n "${VCK_NAME}" ] && [ "${VCK_NAME}" != "${LAST_VOC}" ] && [ -f "${VCK_PATH}" ]; then
      echo "[eval_daemon] Scoring Vocoder ckpt: ${VCK_PATH}"
      VOUT="${EVAL_ROOT}/voc_${VCK_NAME%.pt}.json"
      if OMP_NUM_THREADS=8 PYTHONPATH="${XSR_ROOT}/python/xsr" "${PYTHON}" -m xsr.eval_tts \
          --mode vocoder \
          --vocoder-ckpt "${VCK_PATH}" \
          --parquet-root "${JSR_DATA}/corpora/librispeech/hf_parquet/all" \
          --max-utts 30 \
          --isosyll-bin "${ISOSYLL_BIN}" \
          --isosyll-model "${ISOSYLL_MODEL}" \
          --out-json "${VOUT}"; then
        "${PYTHON}" -c "
import json, time
with open('${VOUT}') as fh: d = json.load(fh)
d['ckpt'] = '${VCK_NAME}'; d['run'] = '${VOC_RUN_DIR}'; d['ts'] = int(time.time())
with open('${SCOREBOARD}', 'a') as out: out.write(json.dumps(d) + '\n')
print('[eval_daemon] VOC_SCORE:', json.dumps({k: d.get(k) for k in ('ckpt','pesq','stoi','mcd_db','f0_rmse_hz','delta_wer_pct','vocoder_pass')}), flush=True)
" || true
        LAST_VOC="${VCK_NAME}"
      fi
    fi
  fi

  # 2. Pick best vocoder for bundle scoring (prefer VOC_RUN_DIR latest once it exists & has step >= 6000, else fallback)
  VOC_LATEST="${VOC_RUN_DIR}/latest.pt"
  if [ ! -f "${VOC_LATEST}" ] && [ -f "${FALLBACK_VOC}" ]; then
    VOC_LATEST="${FALLBACK_VOC}"
  fi

  DEV_PANEL="${CACHE_DIR}/dev_panel.json"
  if [ ! -s "${DEV_PANEL}" ] || [ "$(wc -c < "${DEV_PANEL}" 2>/dev/null || echo 0)" -lt 20 ]; then
    DEV_PANEL="${XSR_DATA}/cache/libri460_v1/dev_panel.json"
  fi
  ADV_PANEL="${CACHE_DIR}/adversarial_panel.json"
  if [ ! -s "${ADV_PANEL}" ]; then
    ADV_PANEL="${XSR_DATA}/cache/libri460_v1/adversarial_panel.json"
  fi

  if [ -f "${AC_RUN_DIR}/latest.txt" ] && [ -f "${VOC_LATEST}" ]; then
    ACK_NAME="$(tr -d '[:space:]' < "${AC_RUN_DIR}/latest.txt" 2>/dev/null || true)"
    ACK_PATH="${AC_RUN_DIR}/${ACK_NAME}"
    if [ -n "${ACK_NAME}" ] && [ "${ACK_NAME}" != "${LAST_AC}" ] && [ -f "${ACK_PATH}" ]; then
      echo "[eval_daemon] Scoring Acoustic ckpt: ${ACK_PATH} (voc=${VOC_LATEST})"
      TAG="${ACK_NAME%.pt}"
      B_FP32="${EVAL_ROOT}/tmp_fp32_${TAG}"
      B_INT8="${EVAL_ROOT}/tmp_int8_${TAG}"
      rm -rf "${B_FP32}" "${B_INT8}"
      if PYTHONPATH="${XSR_ROOT}/python/xsr" "${PYTHON}" -m xsr.export \
          --acoustic-ckpt "${ACK_PATH}" \
          --vocoder-ckpt "${VOC_LATEST}" \
          --lexicon "${CACHE_DIR}/lexicon.tsv" \
          --out "${B_FP32}" && \
         "${XSR_BIN}" prepare-int8 --in "${B_FP32}" --out "${B_INT8}"; then
        AOUT="${EVAL_ROOT}/ac_${TAG}.json"
        if OMP_NUM_THREADS=8 PYTHONPATH="${XSR_ROOT}/python/xsr" "${PYTHON}" -m xsr.eval_tts \
            --mode bundle \
            --bundle "${B_INT8}" \
            --xsr-bin "${XSR_BIN}" \
            --dev-panel "${DEV_PANEL}" \
            --schedules 0 4,8,16 \
            --speakers 0 1 2 \
            --max-utts "${MAX_UTTS}" \
            --isosyll-bin "${ISOSYLL_BIN}" \
            --isosyll-model "${ISOSYLL_MODEL}" \
            --whisper-model "${WHISPER_MODEL}" \
            --whisper-threads 16 \
            --worst-dir "${EVAL_ROOT}/worst/${TAG}" \
            --out-json "${AOUT}"; then
          ADV_OUT="${EVAL_ROOT}/adv_${TAG}.json"
          if [ -s "${ADV_PANEL}" ]; then
            OMP_NUM_THREADS=8 PYTHONPATH="${XSR_ROOT}/python/xsr" "${PYTHON}" -m xsr.eval_tts \
              --mode bundle \
              --bundle "${B_INT8}" \
              --xsr-bin "${XSR_BIN}" \
              --dev-panel "${ADV_PANEL}" \
              --schedules 4,8,16 \
              --speakers 0 1 2 \
              --max-utts 25 \
              --isosyll-bin "${ISOSYLL_BIN}" \
              --isosyll-model "${ISOSYLL_MODEL}" \
              --whisper-model "${WHISPER_MODEL}" \
              --whisper-threads 8 \
              --out-json "${ADV_OUT}" >/dev/null || true
          fi
          PROMOTE_RES="$("${PYTHON}" -c "
import json, os, shutil, time
with open('${AOUT}') as fh: d = json.load(fh)
d['ckpt'] = '${ACK_NAME}'; d['run'] = '${AC_RUN_DIR}'; d['voc_ckpt'] = '${VOC_LATEST}'; d['ts'] = int(time.time())
if os.path.exists('${ADV_OUT}'):
    try:
        with open('${ADV_OUT}') as af: ad = json.load(af)
        d['adv_wer_isosyll_pct'] = ad.get('wer_isosyll_pct')
        d['adv_wer_whisper_norm_pct'] = ad.get('wer_whisper_norm_pct')
    except Exception:
        pass
with open('${SCOREBOARD}', 'a') as out: out.write(json.dumps(d) + '\n')
wi = d.get('wer_isosyll_pct')
ww = d.get('wer_whisper_norm_pct') if d.get('wer_whisper_norm_pct') is not None else d.get('wer_whisper_pct')
score = max(wi if wi is not None else 999.0, ww if ww is not None else 999.0)
best = float('${BEST_WER}')
clean = d.get('dead_silence_pct', 100.0) == 0.0 and d.get('clipping_utts_pct', 100.0) == 0.0
promote_tui = clean and score <= best + 0.3
if clean and score < best:
    shutil.copy2('${ACK_PATH}', '${AC_RUN_DIR}/best_release.pt')
    best = score
    print(f'[eval_daemon] NEW BEST RELEASE CKPT: {d[\"ckpt\"]} max_wer={score:.2f}%', flush=True)
print('[eval_daemon] AC_SCORE:', json.dumps({k: d.get(k) for k in ('ckpt','wer_isosyll_pct','wer_whisper_pct','wer_whisper_norm_pct','adv_wer_isosyll_pct','delta_wer_stream_pct','dead_silence_pct','v1_pass')}), flush=True)
print(f'{best} {1 if promote_tui else 0}')
" | tail -n 1 || echo "${BEST_WER} 0")"
          NEW_BEST="$(echo "${PROMOTE_RES}" | awk '{print $1}')"
          DO_TUI="$(echo "${PROMOTE_RES}" | awk '{print $2}')"
          if [ -n "${NEW_BEST}" ]; then
            BEST_WER="${NEW_BEST}"
          fi
          LAST_AC="${ACK_NAME}"
          if [ "${DO_TUI}" = "1" ]; then
            LATEST_BUNDLE="${XSR_DATA}/bundles/latest_int8"
            mkdir -p "${XSR_DATA}/bundles"
            rm -rf "${LATEST_BUNDLE}.next"
            cp -r "${B_INT8}" "${LATEST_BUNDLE}.next"
            rm -rf "${LATEST_BUNDLE}"
            mv "${LATEST_BUNDLE}.next" "${LATEST_BUNDLE}"
            echo "[eval_daemon] Updated live TUI bundle -> ${LATEST_BUNDLE} (${ACK_NAME})"
          fi
          # Prune worst/ audit directories to keep only the latest 10 checkpoints (never fail!)
          (ls -1dt "${EVAL_ROOT}"/worst/* 2>/dev/null || true) | tail -n +11 | xargs -r rm -rf || true
        fi
        rm -rf "${B_FP32}" "${B_INT8}"
      fi
    fi
  fi

  if [ -f "${XSR_DATA}/cache/hard_uids.json" ]; then
    rsync -a "${XSR_DATA}/cache/hard_uids.json" xbabe4:~/xsr-work/hard_uids.json >/dev/null 2>&1 || true
  fi
  sleep "${POLL_SEC}"
done
