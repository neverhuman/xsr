#!/usr/bin/env bash
# Zero-idle auto-hot-join watchdog for xbabe1 (RTX 4090) & xbabe2 (RTX 3090).
# NEVER disrupts active jope GPU jobs — polls every 60s and attaches each GPU directly to
# xbabe3:8765 XSR-StreamSync Hub the moment its VRAM usage drops below 3000 MiB!
set -euo pipefail

MODE="${1:-vocoder}" # vocoder | e2e
HUB_ADDR="${HUB_ADDR:-192.168.68.54:8765}"
XSR_DATA="${XSR_DATA:-/mnt/xbabe3-external/xsr}"
LOG="${XSR_DATA}/logs/autojoin_${MODE}.log"

log() {
  printf '[autojoin %s] %s\n' "$(date '+%H:%M:%S')" "$*" | tee -a "${LOG}"
}

check_and_join() {
  local host="$1"
  local rank="$2"
  local bs="$3"
  local bsec="$4"
  local maxb="$5"

  # Already running our worker?
  if ssh -o BatchMode=yes -o ConnectTimeout=5 "${host}" "pgrep -f '[x]sr\.train_(vocoder|e2e)' >/dev/null 2>&1"; then
    return 0
  fi

  local used_mb
  used_mb="$(ssh -o BatchMode=yes -o ConnectTimeout=5 "${host}" \
    "nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -n1" 2>/dev/null || echo 99999)"
  used_mb="${used_mb//[^0-9]/}"
  if [ -z "${used_mb}" ] || [ "${used_mb}" -ge 3000 ]; then
    return 0
  fi

  log "${host} GPU is FREE (${used_mb} MiB used)! Syncing code & hot-joining ${MODE} StreamSync hub ${HUB_ADDR}..."
  ssh -o BatchMode=yes "${host}" "mkdir -p /dev/shm/xsr/repo/python /dev/shm/xsr/runs/hotjoin_${MODE}"
  rsync -a --exclude '__pycache__' /home/ubuntu/xsr/python/ "${host}:/dev/shm/xsr/repo/python/"
  rsync -a "${XSR_DATA}/cache/libri960_v1/" "${host}:/dev/shm/xsr/cache/libri960_v1/"

  if [ "${MODE}" = "vocoder" ]; then
    ssh -n -f "${host}" "setsid env OMP_NUM_THREADS=8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=/dev/shm/xsr/repo/python/xsr \
      \"\$HOME/jsr/.venv/bin/python\" -m xsr.train_vocoder \
        --preset VOCOS_M_LA2_COLA \
        --splits train.clean.100 train.clean.360 \
        --parquet-root \"\$HOME/jsr-data/corpora/librispeech/hf_parquet/all\" \
        --cmvn /dev/shm/xsr/cache/libri960_v1/global_cmvn.npz \
        --out /dev/shm/xsr/runs/hotjoin_vocoder \
        --steps 200000 --batch-size ${bs} --crop-frames 128 --past-ctx-frames 56 --prefetch-workers 6 \
        --lr 2.0e-4 --warmup 1000 --adv-start 0 --mel-weight 45.0 --mr-stft-weight 2.0 --awp-weight 1.0 --fm-weight 2.0 \
        --device cuda --streamsync-hub ${HUB_ADDR} --streamsync-worker-id ${host}-vocos --streamsync-frags 4 --streamsync-h-frag 8 \
        --worker-rank ${rank} --worker-world 4 --log-every 50 --save-every 50000 --keep-last 1 \
      > /dev/shm/xsr/runs/hotjoin_vocoder/worker.log 2>&1 < /dev/null &"
  else
    ssh -o BatchMode=yes "${host}" "mkdir -p /dev/shm/xsr/jsr_critic"
    rsync -a "${XSR_DATA}/runs/v1_release/soup_v1_0_0.pt" "${host}:/dev/shm/xsr/seed_ac.pt"
    rsync -a "${XSR_DATA}/runs/vocos_m_la2_cola_v11/hub/latest.pt" "${host}:/dev/shm/xsr/seed_voc.pt"
    rsync -a "/mnt/xbabe3-external/jsr/h48-latency/data/mfa_train960_v1/mfa_phones_train960_v1.npz" "${host}:/dev/shm/xsr/mfa_phones_train960_v1.npz"
    rsync -a "/mnt/xbabe3-external/jsr/h48-latency/runs/bpe1024_clean_v1/model-00100000.pt" "${host}:/dev/shm/xsr/jsr_critic/model-00100000.pt" 2>/dev/null || true
    rsync -a "/mnt/xbabe3-external/jsr/tokenizers/librispeech_train_bpe1024.model" "${host}:/dev/shm/xsr/jsr_critic/librispeech_train_bpe1024.model" 2>/dev/null || true
    ssh -n -f "${host}" "setsid env OMP_NUM_THREADS=8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=/dev/shm/xsr/repo/python/xsr \
      \"\$HOME/jsr/.venv/bin/python\" -m xsr.train_e2e \
        --acoustic-ckpt /dev/shm/xsr/seed_ac.pt \
        --vocoder-ckpt /dev/shm/xsr/seed_voc.pt \
        --splits train.clean.100 train.clean.360 \
        --parquet-root \"\$HOME/jsr-data/corpora/librispeech/hf_parquet/all\" \
        --mfa /dev/shm/xsr/mfa_phones_train960_v1.npz \
        --cache-dir /dev/shm/xsr/cache/libri960_v1 \
        --jsr-critic-ckpt /dev/shm/xsr/jsr_critic/model-00100000.pt \
        --jsr-tokenizer /dev/shm/xsr/jsr_critic/librispeech_train_bpe1024.model \
        --out /dev/shm/xsr/runs/hotjoin_e2e \
        --qat-int8 \
        --steps 40000 --batch-seconds ${bsec} --max-batch-size ${maxb} --prefetch-workers 6 \
        --device cuda --streamsync-hub ${HUB_ADDR} --streamsync-worker-id ${host}-e2e --streamsync-frags 4 --streamsync-h-frag 8 \
        --worker-rank ${rank} --worker-world 4 --log-every 25 --save-every 50000 --keep-last 1 \
      > /dev/shm/xsr/runs/hotjoin_e2e/worker.log 2>&1 < /dev/null &"
  fi
  log "${host} hot-joined ${MODE} fleet!"
}

log "Auto-hot-join watchdog started (mode=${MODE}, hub=${HUB_ADDR}); respecting active jope jobs."
while true; do
  # Exit cleanly if hub is stopped
  if ! curl -sf http://127.0.0.1:8766/status >/dev/null 2>&1; then
    log "StreamSync hub :8766 offline; exiting watchdog."
    exit 0
  fi
  check_and_join xbabe1 2 48 240.0 32 || true
  check_and_join xbabe2 3 48 200.0 28 || true
  sleep 60
done
