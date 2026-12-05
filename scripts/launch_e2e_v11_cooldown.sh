#!/usr/bin/env bash
# Phase B: Smart 4-Group Differential LR + TTUR + Steep Cosine-to-Floor Cooldown (1,000 steps)
# Continues seamlessly from Phase A's latest Joint E2E hub checkpoint into a low-noise,
# INT8-quantization-aligned, phase-locked minimum ready for Top-3 Cooldown Basin Model Soup!
set -euo pipefail

XSR_DATA="${XSR_DATA:-/mnt/xbabe3-external/xsr}"
JSR_DATA="${JSR_DATA:-/mnt/xbabe3-external/jsr}"
CACHE_DIR="${XSR_DATA}/cache/libri960_v1"
MFA_PATH="${JSR_DATA}/h48-latency/data/mfa_train960_v1/mfa_phones_train960_v1.npz"
JSR_CRITIC="${XSR_DATA}/jsr_critic/model-00100000.pt"
JSR_TOK="${XSR_DATA}/jsr_critic/librispeech_train_bpe1024.model"
RUN_A="${XSR_DATA}/runs/e2e_v11_clean/hub"
RUN_B="${XSR_DATA}/runs/e2e_v11_cooldown"

echo "[e2e-cool] 1. Stop Phase A workers cleanly (flushes final Phase A hub checkpoint!)..."
pkill -TERM -f '[x]sr\.train_(vocoder|e2e)' 2>/dev/null || true
pkill -TERM -f '[x]sr\.streamsync_hub' 2>/dev/null || true
pkill -TERM -f '[f]leet_autojoin_watchdog' 2>/dev/null || true
ssh -o BatchMode=yes xbabe4 'pkill -TERM -f "[x]sr\.train_(vocoder|e2e)" 2>/dev/null || true'
sleep 5
pkill -KILL -f '[x]sr\.train_(vocoder|e2e)' 2>/dev/null || true
pkill -KILL -f '[x]sr\.streamsync_hub' 2>/dev/null || true
ssh -o BatchMode=yes xbabe4 'pkill -KILL -f "[x]sr\.train_(vocoder|e2e)" 2>/dev/null || true'
sleep 1

# Pick newest intact hub_sync_*.pt from Phase A
SEED_E2E="$(ls -1t "${RUN_A}"/hub_sync_*.pt | head -n1)"
if [ -z "${SEED_E2E}" ] || [ ! -f "${SEED_E2E}" ]; then
  echo "[e2e-cool] ERROR: no Phase A hub_sync_*.pt found in ${RUN_A}" >&2
  exit 1
fi
echo "[e2e-cool] Seeding Phase B Smart Cooldown from ${SEED_E2E}..."

mkdir -p "${RUN_B}/hub" "${RUN_B}/worker0" "${XSR_DATA}/jsr_critic" "${XSR_DATA}/logs"
if [ ! -f "${JSR_CRITIC}" ]; then
  echo "[e2e-cool] Pulling JSR ASR WER Critic from xbabe4 -> ${XSR_DATA}/jsr_critic/..."
  rsync -a xbabe4:~/xsr-work/jsr_critic/ "${XSR_DATA}/jsr_critic/"
fi

echo "[e2e-cool] 2. Sync updated 4-group Smart LR train_e2e.py & Phase A seed -> xbabe4..."
rsync -a --exclude '__pycache__' /home/ubuntu/xsr/python/ xbabe4:~/xsr-work/repo/python/
rsync -a "${SEED_E2E}" xbabe4:~/xsr-work/seeds/seed_e2e_phase_a.pt

echo "[e2e-cool] 3. Start Cooldown StreamSync Hub (gentler outer_lr=0.45, save_every_syncs=20 for Top-3 Soup!)..."
rm -rf "${RUN_B}/hub"/*
setsid env OMP_NUM_THREADS=4 PYTHONPATH=/home/ubuntu/xsr/python/xsr \
  /home/ubuntu/jsr/.venv/bin/python -m xsr.streamsync_hub \
    --host 0.0.0.0 --port 8765 --http-port 8766 \
    --outer-lr 0.45 --outer-momentum 0.2 --scale-mode sqrt_k --max-lag 6 \
    --ema-decay 0.992 \
    --out "${RUN_B}/hub" --save-every-syncs 20 \
  > "${XSR_DATA}/logs/e2e_cool_hub.log" 2>&1 < /dev/null &
sleep 3

echo "[e2e-cool] 4. Launch xbabe3 RTX 3090 Smart Cooldown (1000 steps, 4-group LR, TTUR 2.5x disc, 3% cosine floor, JSR WER Critic!)..."
setsid env OMP_NUM_THREADS=8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=/home/ubuntu/xsr/python/xsr \
  /home/ubuntu/jsr/.venv/bin/python -m xsr.train_e2e \
    --init-e2e-ckpt "${SEED_E2E}" \
    --splits train.clean.100 train.clean.360 \
    --parquet-root "${JSR_DATA}/corpora/librispeech/hf_parquet/all" \
    --mfa "${MFA_PATH}" \
    --cache-dir "${CACHE_DIR}" \
    --out "${RUN_B}/worker0" \
    --steps 1000 --warmup 80 \
    --crop-frames 128 --past-ctx-frames 48 \
    --batch-seconds 150.0 --max-batch-size 16 --prefetch-workers 6 \
    --lr-vocos 8.0e-5 --lr-acoustic 2.5e-5 --lr-disc 2.2e-4 --lr-min-ratio 0.03 --disc-skip-below 10.0 \
    --ac-weight 12.0 --freq-delta-weight 5.0 --mel-gan-weight 1.2 \
    --mel-weight 45.0 --mr-stft-weight 2.0 --awp-weight 1.5 --fm-weight 2.0 \
    --chunk-modes 0 4 8 --prosody-ss-prob 0.50 \
    --qat-int8 \
    --jsr-critic-ckpt "${JSR_CRITIC}" --jsr-tokenizer "${JSR_TOK}" --jsr-every 4 --jsr-ctc-weight 0.04 --jsr-feat-weight 0.10 \
    --device cuda \
    --streamsync-hub 127.0.0.1:8765 --streamsync-worker-id xbabe3-3090-cool \
    --streamsync-frags 4 --streamsync-h-frag 8 \
    --worker-rank 0 --worker-world 4 \
    --log-every 25 --save-every 500 --keep-last 3 \
  > "${XSR_DATA}/logs/e2e_cool_xbabe3.log" 2>&1 < /dev/null &

echo "[e2e-cool]   Waiting for xbabe3 RTX 3090 to seed Cooldown Hub..."
for _ in $(seq 1 45); do
  if curl -sf http://127.0.0.1:8766/status | grep -q '"initialized": true'; then
    break
  fi
  sleep 2
done

echo "[e2e-cool] 5. Join xbabe4 Apple M3 Ultra into Smart Cooldown Hub..."
ssh -n -f xbabe4 "nohup env OMP_NUM_THREADS=8 PYTHONPATH=\"\$HOME/xsr-work/repo/python/xsr\" \
  \"\$HOME/venvs/evr/bin/python\" -m xsr.train_e2e \
    --init-e2e-ckpt \"\$HOME/xsr-work/seeds/seed_e2e_phase_a.pt\" \
    --splits train.clean.100 train.clean.360 \
    --parquet-root \"\$HOME/jsr-train/data/corpora/librispeech/hf_parquet/all\" \
    --mfa \"\$HOME/xsr-work/seeds/mfa_phones_train960_v1.npz\" \
    --cache-dir \"\$HOME/xsr-work/cache/libri960_v1\" \
    --out \"\$HOME/xsr-work/runs/e2e_v11_cooldown\" \
    --steps 1000 --warmup 80 \
    --crop-frames 128 --past-ctx-frames 48 \
    --batch-seconds 90.0 --max-batch-size 10 --prefetch-workers 4 \
    --lr-vocos 8.0e-5 --lr-acoustic 2.5e-5 --lr-disc 2.2e-4 --lr-min-ratio 0.03 --disc-skip-below 10.0 \
    --ac-weight 12.0 --freq-delta-weight 5.0 --mel-gan-weight 1.2 \
    --mel-weight 45.0 --mr-stft-weight 2.0 --awp-weight 1.5 --fm-weight 2.0 \
    --chunk-modes 0 4 8 --prosody-ss-prob 0.50 \
    --qat-int8 \
    --jsr-critic-ckpt \"\$HOME/xsr-work/jsr_critic/model-00100000.pt\" \
    --jsr-tokenizer \"\$HOME/xsr-work/jsr_critic/librispeech_train_bpe1024.model\" \
    --jsr-every 8 --jsr-ctc-weight 0.04 --jsr-feat-weight 0.10 \
    --device mps \
    --streamsync-hub 192.168.68.54:8765 --streamsync-worker-id xbabe4-m3ultra-cool \
    --streamsync-frags 4 --streamsync-h-frag 8 \
    --worker-rank 1 --worker-world 4 \
    --log-every 25 --save-every 1000 --keep-last 1 \
  > \"\$HOME/xsr-work/runs/e2e_v11_cooldown/worker.log\" 2>&1 < /dev/null &"

sleep 2
curl -sf http://127.0.0.1:8766/status || true
echo ""
echo "[e2e-cool] LIVE: Phase B Smart 4-Group LR + TTUR + Cosine-to-Floor Cooldown running!"
