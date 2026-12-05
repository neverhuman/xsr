#!/usr/bin/env bash
# Launch Maximum-Throughput Multi-Node Stage 2 Joint E2E Adversarial + Unified QAT (`e2e_v11_clean`) across:
#   - xbabe3 RTX 3090 (24 GB, 350W): StreamSync Hub (:8765/:8766) + CUDA Worker #0
#   - xbabe4 M3 Ultra (80c GPU, 512 GB RAM): MPS StreamSync Worker #1
#   - xbabe1 RTX 4090 & xbabe2 RTX 3090: Auto-hot-join watchdog (attaches once jope frees VRAM)
set -euo pipefail

XSR_DATA="${XSR_DATA:-/mnt/xbabe3-external/xsr}"
JSR_DATA="${JSR_DATA:-/mnt/xbabe3-external/jsr}"
CACHE_DIR="${XSR_DATA}/cache/libri960_v1"
AC_CKPT="${AC_CKPT:-${XSR_DATA}/runs/v1_release/soup_v1_0_0.pt}"
VOC_CKPT="${VOC_CKPT:-${XSR_DATA}/runs/vocos_m_la2_cola_v11/hub/latest.pt}"
MFA_PATH="${JSR_DATA}/h48-latency/data/mfa_train960_v1/mfa_phones_train960_v1.npz"
JSR_CRITIC="${JSR_DATA}/h48-latency/runs/bpe1024_clean_v1/model-00100000.pt"
JSR_TOK="${JSR_DATA}/tokenizers/librispeech_train_bpe1024.model"
RUN_E2E="${RUN_E2E:-${XSR_DATA}/runs/e2e_v11_clean}"

if [ ! -f "${VOC_CKPT}" ]; then
  echo "[e2e-v11] ERROR: missing Stage-1 vocoder checkpoint: ${VOC_CKPT}" >&2
  exit 1
fi

mkdir -p "${RUN_E2E}/hub" "${RUN_E2E}/worker0" "${XSR_DATA}/logs"

echo "[e2e-v11] 1. Stop any prior xsr vocoder/e2e/hub/autojoin processes (NEVER touch jope!)..."
pkill -TERM -f '[x]sr\.train_(vocoder|e2e)' 2>/dev/null || true
pkill -TERM -f '[x]sr\.streamsync_hub' 2>/dev/null || true
pkill -TERM -f '[f]leet_autojoin_watchdog' 2>/dev/null || true
ssh -o BatchMode=yes xbabe4 'pkill -TERM -f "[x]sr\.train_(vocoder|e2e)" 2>/dev/null || true'
sleep 3
pkill -KILL -f '[x]sr\.train_(vocoder|e2e)' 2>/dev/null || true
pkill -KILL -f '[x]sr\.streamsync_hub' 2>/dev/null || true
ssh -o BatchMode=yes xbabe4 'pkill -KILL -f "[x]sr\.train_(vocoder|e2e)" 2>/dev/null || true'
sleep 1

echo "[e2e-v11] 2. Sync updated xsr Python code, seeds, MFA & CMVN to xbabe4..."
ssh -o BatchMode=yes xbabe4 "mkdir -p ~/xsr-work/repo/python ~/xsr-work/runs/e2e_v11_clean ~/xsr-work/cache/libri960_v1 ~/xsr-work/seeds"
rsync -a --exclude '__pycache__' /home/ubuntu/xsr/python/ xbabe4:~/xsr-work/repo/python/
rsync -a "${CACHE_DIR}/" xbabe4:~/xsr-work/cache/libri960_v1/
rsync -a "${AC_CKPT}" xbabe4:~/xsr-work/seeds/seed_ac.pt
rsync -a "${VOC_CKPT}" xbabe4:~/xsr-work/seeds/seed_voc.pt
rsync -a "${MFA_PATH}" xbabe4:~/xsr-work/seeds/mfa_phones_train960_v1.npz

echo "[e2e-v11] 3. Start XSR-StreamSync Hub on xbabe3:8765/:8766..."
INIT_HUB_ARG=()
if [ -f "${RUN_E2E}/hub/latest.pt" ]; then
  INIT_HUB_ARG=(--init-ckpt "${RUN_E2E}/hub/latest.pt")
fi
setsid env OMP_NUM_THREADS=4 PYTHONPATH=/home/ubuntu/xsr/python/xsr \
  /home/ubuntu/jsr/.venv/bin/python -m xsr.streamsync_hub \
    --host 0.0.0.0 --port 8765 --http-port 8766 \
    --outer-lr 0.6 --outer-momentum 0.2 --scale-mode sqrt_k --max-lag 6 \
    --out "${RUN_E2E}/hub" --save-every-syncs 25 \
    "${INIT_HUB_ARG[@]}" \
  >> "${XSR_DATA}/logs/e2e_v11_hub.log" 2>&1 < /dev/null &
sleep 3

echo "[e2e-v11] 4. Launch xbabe3 RTX 3090 Worker #0 (Joint Acoustic+Vocos + Unified INT8 QAT + 2D Mel PatchGAN + JSR WER Guardrail)..."
CRITIC_ARGS=()
if [ -f "${JSR_CRITIC}" ] && [ -f "${JSR_TOK}" ]; then
  CRITIC_ARGS=(--jsr-critic-ckpt "${JSR_CRITIC}" --jsr-tokenizer "${JSR_TOK}" --jsr-every 4 --jsr-ctc-weight 0.04 --jsr-feat-weight 0.10)
fi
setsid env OMP_NUM_THREADS=8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=/home/ubuntu/xsr/python/xsr \
  /home/ubuntu/jsr/.venv/bin/python -m xsr.train_e2e \
    --acoustic-ckpt "${AC_CKPT}" \
    --vocoder-ckpt "${VOC_CKPT}" \
    --splits train.clean.100 train.clean.360 \
    --parquet-root "${JSR_DATA}/corpora/librispeech/hf_parquet/all" \
    --mfa "${MFA_PATH}" \
    --cache-dir "${CACHE_DIR}" \
    --out "${RUN_E2E}/worker0" \
    --steps 25000 --warmup 500 \
    --crop-frames 128 --past-ctx-frames 48 \
    --batch-seconds 140.0 --max-batch-size 16 --prefetch-workers 6 \
    --lr-vocos 1.0e-4 --lr-acoustic 2.5e-5 --lr-disc 1.5e-4 \
    --ac-weight 12.0 --freq-delta-weight 4.0 --mel-gan-weight 1.0 \
    --mel-weight 45.0 --mr-stft-weight 2.0 --awp-weight 1.0 --fm-weight 2.0 \
    --chunk-modes 0 4 8 --prosody-ss-prob 0.50 \
    --qat-int8 \
    "${CRITIC_ARGS[@]}" \
    --device cuda \
    --streamsync-hub 127.0.0.1:8765 --streamsync-worker-id xbabe3-3090-e2e \
    --streamsync-frags 4 --streamsync-h-frag 8 \
    --worker-rank 0 --worker-world 4 \
    --log-every 25 --save-every 1000 --keep-last 3 \
  >> "${XSR_DATA}/logs/e2e_v11_xbabe3.log" 2>&1 < /dev/null &

echo "[e2e-v11]   Waiting for xbabe3 RTX 3090 to seed StreamSync Hub..."
for _ in $(seq 1 60); do
  if curl -sf http://127.0.0.1:8766/status | grep -q '"initialized": true'; then
    break
  fi
  sleep 2
done

echo "[e2e-v11] 5. Join xbabe4 Apple M3 Ultra (80c GPU, 512 GB RAM) into Joint E2E Hub..."
ssh -n -f xbabe4 "nohup env OMP_NUM_THREADS=8 PYTHONPATH=\"\$HOME/xsr-work/repo/python/xsr\" \
  \"\$HOME/venvs/evr/bin/python\" -m xsr.train_e2e \
    --acoustic-ckpt \"\$HOME/xsr-work/seeds/seed_ac.pt\" \
    --vocoder-ckpt \"\$HOME/xsr-work/seeds/seed_voc.pt\" \
    --splits train.clean.100 train.clean.360 \
    --parquet-root \"\$HOME/jsr-train/data/corpora/librispeech/hf_parquet/all\" \
    --mfa \"\$HOME/xsr-work/seeds/mfa_phones_train960_v1.npz\" \
    --cache-dir \"\$HOME/xsr-work/cache/libri960_v1\" \
    --out \"\$HOME/xsr-work/runs/e2e_v11_clean\" \
    --steps 25000 --warmup 500 \
    --crop-frames 128 --past-ctx-frames 48 \
    --batch-seconds 90.0 --max-batch-size 10 --prefetch-workers 4 \
    --lr-vocos 1.0e-4 --lr-acoustic 2.5e-5 --lr-disc 1.5e-4 \
    --ac-weight 12.0 --freq-delta-weight 4.0 --mel-gan-weight 1.0 \
    --mel-weight 45.0 --mr-stft-weight 2.0 --awp-weight 1.0 --fm-weight 2.0 \
    --chunk-modes 0 4 8 --prosody-ss-prob 0.50 \
    --qat-int8 \
    --device mps \
    --streamsync-hub 192.168.68.54:8765 --streamsync-worker-id xbabe4-m3ultra-e2e \
    --streamsync-frags 4 --streamsync-h-frag 8 \
    --worker-rank 1 --worker-world 4 \
    --log-every 25 --save-every 5000 --keep-last 1 \
  > \"\$HOME/xsr-work/runs/e2e_v11_clean/worker.log\" 2>&1 < /dev/null &"

echo "[e2e-v11] 6. Start Auto-Hot-Join Watchdog for xbabe1 (RTX 4090) & xbabe2 (RTX 3090)..."
chmod +x /home/ubuntu/xsr/scripts/fleet_autojoin_watchdog.sh
setsid /home/ubuntu/xsr/scripts/fleet_autojoin_watchdog.sh e2e \
  >> "${XSR_DATA}/logs/autojoin_e2e.log" 2>&1 < /dev/null &

sleep 2
curl -sf http://127.0.0.1:8766/status || true
echo ""
echo "[e2e-v11] LIVE: Joint E2E + Unified QAT running on xbabe3 + xbabe4 + Watchdog(xbabe1/xbabe2)!"
