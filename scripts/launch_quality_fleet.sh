#!/usr/bin/env bash
# Launch Maximum-Throughput Multi-Node Stage 1 Vocoder (`VOCOS_M_LA2_COLA` v1.1) across:
#   - xbabe3 RTX 3090 (24 GB, 350W): StreamSync Hub (:8765/:8766) + CUDA Worker #0 (B=64, 6-thread prefetch)
#   - xbabe4 M3 Ultra (80c GPU, 512 GB RAM): MPS StreamSync Worker #1 (B=48, 4-thread prefetch)
#   - xbabe1 RTX 4090 & xbabe2 RTX 3090: Auto-hot-join watchdog (attaches automatically once jope frees VRAM)
set -euo pipefail

XSR_DATA="${XSR_DATA:-/mnt/xbabe3-external/xsr}"
JSR_DATA="${JSR_DATA:-/mnt/xbabe3-external/jsr}"
CACHE_DIR="${XSR_DATA}/cache/libri960_v1"
RUN_VOC="${RUN_VOC:-${XSR_DATA}/runs/vocos_m_la2_cola_v11}"
INIT_VOC="${INIT_VOC:-${XSR_DATA}/runs/vocos_m_la2_libri460_v1/ckpt_0012000.pt}"

mkdir -p "${RUN_VOC}/hub" "${RUN_VOC}/worker0" "${XSR_DATA}/logs"

echo "[v1.1-vocos] 1. Stop any prior xsr vocoder/hub/autojoin processes (NEVER touch jope!)..."
pkill -TERM -f '[x]sr\.train_vocoder' 2>/dev/null || true
pkill -TERM -f '[x]sr\.streamsync_hub' 2>/dev/null || true
pkill -TERM -f '[f]leet_autojoin_watchdog' 2>/dev/null || true
ssh -o BatchMode=yes xbabe4 'pkill -TERM -f "[x]sr\.train_(vocoder|e2e)" 2>/dev/null || true'
sleep 2
pkill -KILL -f '[x]sr\.train_vocoder' 2>/dev/null || true
pkill -KILL -f '[x]sr\.streamsync_hub' 2>/dev/null || true
ssh -o BatchMode=yes xbabe4 'pkill -KILL -f "[x]sr\.train_(vocoder|e2e)" 2>/dev/null || true'
sleep 1

echo "[v1.1-vocos] 2. Sync updated xsr Python code & warm-start checkpoint to xbabe4..."
ssh -o BatchMode=yes xbabe4 "mkdir -p ~/xsr-work/repo/python ~/xsr-work/runs/vocos_m_la2_cola_v11 ~/xsr-work/cache/libri960_v1"
rsync -a --exclude '__pycache__' /home/ubuntu/xsr/python/ xbabe4:~/xsr-work/repo/python/
rsync -a "${CACHE_DIR}/global_cmvn.npz" xbabe4:~/xsr-work/cache/libri960_v1/

echo "[v1.1-vocos] 3. Start XSR-StreamSync Hub on xbabe3:8765/:8766..."
INIT_HUB_ARG=()
if [ -f "${RUN_VOC}/hub/latest.pt" ]; then
  INIT_HUB_ARG=(--init-ckpt "${RUN_VOC}/hub/latest.pt")
fi
setsid env OMP_NUM_THREADS=4 PYTHONPATH=/home/ubuntu/xsr/python/xsr \
  /home/ubuntu/jsr/.venv/bin/python -m xsr.streamsync_hub \
    --host 0.0.0.0 --port 8765 --http-port 8766 \
    --outer-lr 0.7 --outer-momentum 0.2 --scale-mode sqrt_k --max-lag 6 \
    --out "${RUN_VOC}/hub" --save-every-syncs 100 \
    "${INIT_HUB_ARG[@]}" \
  >> "${XSR_DATA}/logs/vocos_v11_hub.log" 2>&1 < /dev/null &
sleep 3

echo "[v1.1-vocos] 4. Launch xbabe3 RTX 3090 Worker #0 (B=64, past_ctx=56, Complex MB-STFTD + MPD + AWP, strict FP32 head)..."
INIT_ARG=()
if [ -f "${RUN_VOC}/worker0/latest.pt" ]; then
  INIT_ARG=(--resume "${RUN_VOC}/worker0/latest.pt")
elif [ ! -f "${RUN_VOC}/hub/latest.pt" ] && [ -f "${INIT_VOC}" ]; then
  INIT_ARG=(--init-weights "${INIT_VOC}")
fi
setsid env OMP_NUM_THREADS=8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=/home/ubuntu/xsr/python/xsr \
  /home/ubuntu/jsr/.venv/bin/python -m xsr.train_vocoder \
    --preset VOCOS_M_LA2_COLA \
    --splits train.clean.100 train.clean.360 \
    --parquet-root "${JSR_DATA}/corpora/librispeech/hf_parquet/all" \
    --cmvn "${CACHE_DIR}/global_cmvn.npz" \
    --out "${RUN_VOC}/worker0" \
    "${INIT_ARG[@]}" \
    --steps 150000 --batch-size 48 --crop-frames 128 --past-ctx-frames 56 --prefetch-workers 8 \
    --lr 2.0e-4 --warmup 1000 --adv-start 200 \
    --mel-weight 45.0 --mr-stft-weight 2.0 --awp-weight 1.0 --fm-weight 2.0 --bal-weight 0.05 \
    --device cuda \
    --streamsync-hub 127.0.0.1:8765 --streamsync-worker-id xbabe3-3090-vocos \
    --streamsync-frags 4 --streamsync-h-frag 8 \
    --worker-rank 0 --worker-world 4 \
    --log-every 50 --save-every 2000 --keep-last 3 \
  >> "${XSR_DATA}/logs/vocos_v11_xbabe3.log" 2>&1 < /dev/null &

echo "[v1.1-vocos]   Waiting for xbabe3 RTX 3090 to seed StreamSync Hub..."
for _ in $(seq 1 45); do
  if curl -sf http://127.0.0.1:8766/status | grep -q '"initialized": true'; then
    break
  fi
  sleep 2
done

echo "[v1.1-vocos] 5. Join xbabe4 Apple M3 Ultra (80-core GPU, 512 GB RAM, B=48) into StreamSync Hub..."
ssh -n -f xbabe4 "nohup env OMP_NUM_THREADS=8 PYTHONPATH=\"\$HOME/xsr-work/repo/python/xsr\" \
  \"\$HOME/venvs/evr/bin/python\" -m xsr.train_vocoder \
    --preset VOCOS_M_LA2_COLA \
    --splits train.clean.100 train.clean.360 \
    --parquet-root \"\$HOME/jsr-train/data/corpora/librispeech/hf_parquet/all\" \
    --cmvn \"\$HOME/xsr-work/cache/libri960_v1/global_cmvn.npz\" \
    --out \"\$HOME/xsr-work/runs/vocos_m_la2_cola_v11\" \
    --steps 150000 --batch-size 24 --crop-frames 128 --past-ctx-frames 56 --prefetch-workers 4 \
    --lr 2.0e-4 --warmup 1000 --adv-start 200 \
    --mel-weight 45.0 --mr-stft-weight 2.0 --awp-weight 1.0 --fm-weight 2.0 --bal-weight 0.05 \
    --device mps \
    --streamsync-hub 192.168.68.54:8765 --streamsync-worker-id xbabe4-m3ultra-vocos \
    --streamsync-frags 4 --streamsync-h-frag 8 \
    --worker-rank 1 --worker-world 4 \
    --log-every 25 --save-every 10000 --keep-last 1 \
  > \"\$HOME/xsr-work/runs/vocos_m_la2_cola_v11/worker.log\" 2>&1 < /dev/null &"

echo "[v1.1-vocos] 6. Start Auto-Hot-Join Watchdog for xbabe1 (RTX 4090) & xbabe2 (RTX 3090)..."
chmod +x /home/ubuntu/xsr/scripts/fleet_autojoin_watchdog.sh
setsid /home/ubuntu/xsr/scripts/fleet_autojoin_watchdog.sh vocoder \
  >> "${XSR_DATA}/logs/autojoin_vocoder.log" 2>&1 < /dev/null &

sleep 2
curl -sf http://127.0.0.1:8766/status || true
echo ""
echo "[v1.1-vocos] LIVE: xbabe3 (RTX 3090) + xbabe4 (M3 Ultra) + Auto-Join Watchdog (xbabe1/xbabe2)!"
