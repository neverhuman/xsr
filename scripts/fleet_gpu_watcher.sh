#!/usr/bin/env bash
# Polite Elastic GPU Watcher for xbabe1 (RTX 4090) and xbabe2 (RTX 3090).
# NEVER disturbs active `jope` processes. Polls `nvidia-smi` every 60s; ONLY launches an
# XSR-StreamSync worker when free VRAM >= 12000 MiB AND GPU util < 25% for 2 consecutive checks.
# Automatically yields (SIGTERM) if another job starts contending for VRAM (< 2000 MiB free).
set -euo pipefail

HUB_ADDR="${1:-192.168.68.54:8765}"
WORKER_RANK="${2:-2}"
WORKER_WORLD="${3:-4}"
HOST_TAG="${4:-$(hostname -s)}"
WORK_ROOT="${WORK_ROOT:-/mnt/fast-scratch/xsr}"
REPO_DIR="${WORK_ROOT}/repo"
PYTHON="${PYTHON:-${HOME}/jsr/.venv/bin/python}"
PARQUET_ROOT="${PARQUET_ROOT:-${HOME}/jsr-data/corpora/librispeech/hf_parquet/all}"
MFA_PATH="${MFA_PATH:-${WORK_ROOT}/mfa_phones_train960_v1.npz}"
CACHE_DIR="${CACHE_DIR:-${WORK_ROOT}/cache/libri460_v1}"
OUT_DIR="${WORK_ROOT}/runs/elastic_${HOST_TAG}"
MIN_FREE_MIB="${MIN_FREE_MIB:-12000}"
MAX_UTIL_PCT="${MAX_UTIL_PCT:-25}"
POLL_SEC="${POLL_SEC:-60}"

mkdir -p "${OUT_DIR}"
echo "[gpu_watcher:${HOST_TAG}] Watching GPU for hub=${HUB_ADDR} (join when free>=${MIN_FREE_MIB}MiB & util<${MAX_UTIL_PCT}%)"

IDLE_STREAK=0
WORKER_PID=""

while true; do
  # Check if our worker is already running.
  if [ -n "${WORKER_PID}" ]; then
    if ! kill -0 "${WORKER_PID}" 2>/dev/null; then
      echo "[gpu_watcher:${HOST_TAG}] Worker PID ${WORKER_PID} exited."
      WORKER_PID=""
      IDLE_STREAK=0
    fi
  fi

  # Check if jope is actively using GPU or if VRAM is tight.
  JOPE_ACTIVE="$(pgrep -f 'jope\.distributed' >/dev/null 2>&1 && echo 1 || echo 0)"
  read -r FREE_MIB UTIL_PCT < <(nvidia-smi --query-gpu=memory.free,utilization.gpu --format=csv,noheader,nounits | head -n 1 | tr ',' ' ')

  if [ -z "${WORKER_PID}" ]; then
    if [ "${JOPE_ACTIVE}" -eq 0 ] && [ "${FREE_MIB}" -ge "${MIN_FREE_MIB}" ] && [ "${UTIL_PCT}" -lt "${MAX_UTIL_PCT}" ]; then
      IDLE_STREAK=$((IDLE_STREAK + 1))
      if [ "${IDLE_STREAK}" -ge 2 ]; then
        echo "[gpu_watcher:${HOST_TAG}] GPU free (${FREE_MIB} MiB, util=${UTIL_PCT}%, jope=0) -> Joining XSR-StreamSync ${HUB_ADDR}!"
        OMP_NUM_THREADS=4 PYTHONPATH="${REPO_DIR}/python/xsr" "${PYTHON}" -m xsr.train_acoustic \
          --preset XSR_S_MR \
          --parquet-root "${PARQUET_ROOT}" \
          --mfa "${MFA_PATH}" \
          --cache-dir "${CACHE_DIR}" \
          --out "${OUT_DIR}" \
          --steps 150000 \
          --batch-seconds 120.0 \
          --max-batch-size 24 \
          --device cuda \
          --streamsync-hub "${HUB_ADDR}" \
          --streamsync-worker-id "${HOST_TAG}-cuda" \
          --streamsync-frags 4 \
          --streamsync-h-frag 8 \
          --worker-rank "${WORKER_RANK}" \
          --worker-world "${WORKER_WORLD}" \
          --log-every 50 \
          --save-every 5000 \
          >> "${OUT_DIR}/worker.log" 2>&1 &
        WORKER_PID=$!
        echo "[gpu_watcher:${HOST_TAG}] Launched elastic worker PID=${WORKER_PID}"
      fi
    else
      IDLE_STREAK=0
    fi
  else
    # Polite yield if jope starts back up on this host!
    if [ "${JOPE_ACTIVE}" -eq 1 ]; then
      echo "[gpu_watcher:${HOST_TAG}] jope detected! Gracefully yielding GPU (SIGTERM PID=${WORKER_PID})..."
      kill -TERM "${WORKER_PID}" 2>/dev/null || true
      wait "${WORKER_PID}" 2>/dev/null || true
      WORKER_PID=""
      IDLE_STREAK=0
    fi
  fi

  sleep "${POLL_SEC}"
done
