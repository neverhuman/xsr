#!/usr/bin/env bash
# Launch hardened 4-GPU Dedicated XSR Fleet (v1.0.0 Red-Team Hardened):
#   - xbabe3 RTX 3090  : Stage 1 VOCOS_M_LA2 (d=384, 20ms lookahead, averaged GAN + MR-STFT, batch=48)
#   - xbabe3 CPU       : Hardened XSR-StreamSync Hub (async ckpt writer, keepalive, true active_workers)
#   - xbabe1 RTX 4090  : Stage 2 XSR_S_MR + JsrAsrCritic (w_ctc=0.05) + Prosody SS + MCR-TTS (rank 1/3)
#   - xbabe2 RTX 3090  : Stage 2 XSR_S_MR + JsrAsrCritic (w_ctc=0.05) + Prosody SS + MCR-TTS (rank 2/3)
#   - xbabe4 M3 Ultra  : Stage 2 XSR_S_MR + JsrAsrCritic (w_ctc=0.05) + Prosody SS + MCR-TTS (rank 0/3)
#   - xbabe3 Idle CPUs : Calibrated Dual-Oracle (isosyll v5 + faster-whisper) 12-Detector Eval Daemon
set -euo pipefail

XSR_DATA="${XSR_DATA:-/mnt/xbabe3-external/xsr}"
JSR_DATA="${JSR_DATA:-/mnt/xbabe3-external/jsr}"
CACHE_NAME="${CACHE_NAME:-libri960_v1}"
SPLITS="${SPLITS:-train.clean.100 train.clean.360 train.other.500}"
CACHE_DIR="${XSR_DATA}/cache/${CACHE_NAME}"
RUN_VOC="${RUN_VOC:-${XSR_DATA}/runs/vocos_m_la2_${CACHE_NAME}}"
RUN_AC="${RUN_AC:-${XSR_DATA}/runs/acoustic_s_mr_${CACHE_NAME}}"
INIT_AC="${INIT_AC:-${XSR_DATA}/runs/acoustic_s_mr_libri460/best_release.pt}"

mkdir -p "${RUN_VOC}" "${RUN_AC}" "${XSR_DATA}/evals" "${XSR_DATA}/logs"

echo "[4gpu] 1. Sync latest xsr Python code + ${CACHE_NAME} cache + JSR Critic across xbabe1/xbabe2/xbabe4..."
ssh xbabe1 "mkdir -p /dev/shm/xsr/jsr_critic /dev/shm/xsr/runs/acoustic_xbabe1 /dev/shm/xsr/repo/python /dev/shm/xsr/cache/${CACHE_NAME}" &
ssh xbabe2 "mkdir -p /dev/shm/xsr/jsr_critic /dev/shm/xsr/runs/acoustic_xbabe2 /dev/shm/xsr/repo/python /dev/shm/xsr/cache/${CACHE_NAME}" &
ssh xbabe4 "mkdir -p ~/xsr-work/jsr_critic ~/xsr-work/runs/acoustic_s_mr_${CACHE_NAME} ~/xsr-work/repo/python ~/xsr-work/cache/${CACHE_NAME}" &
wait

rsync -a --exclude '__pycache__' /home/ubuntu/xsr/python/ xbabe1:/dev/shm/xsr/repo/python/ &
rsync -a --exclude '__pycache__' /home/ubuntu/xsr/python/ xbabe2:/dev/shm/xsr/repo/python/ &
rsync -a --exclude '__pycache__' /home/ubuntu/xsr/python/ xbabe4:~/xsr-work/repo/python/ &
rsync -a "${CACHE_DIR}/" "xbabe1:/dev/shm/xsr/cache/${CACHE_NAME}/" &
rsync -a "${CACHE_DIR}/" "xbabe2:/dev/shm/xsr/cache/${CACHE_NAME}/" &
rsync -a "${CACHE_DIR}/" "xbabe4:~/xsr-work/cache/${CACHE_NAME}/" &
wait

echo "[4gpu] 2. Stop previous acoustic workers cleanly on xbabe1/xbabe2/xbabe4 (separate SSH calls)..."
ssh xbabe1 'pkill -TERM -f "[x]sr\.train_acoustic" 2>/dev/null || true'
ssh xbabe2 'pkill -TERM -f "[x]sr\.train_acoustic" 2>/dev/null || true'
ssh xbabe4 'pkill -TERM -f "[x]sr\.train_acoustic" 2>/dev/null || true'
sleep 3

echo "[4gpu] 3. Start hardened XSR-StreamSync Hub (async ckpt writer) on xbabe3:8765/:8766..."
if [ ! -f "${RUN_AC}/latest.pt" ] && [ -f "${INIT_AC}" ]; then
  # Warm-start hub seed by initializing xbabe1 with --init-weights (handles 1172 -> 2338 spk_emb expansion!)
  echo "[4gpu]   Will seed fresh ${CACHE_NAME} hub from ${INIT_AC} via first worker!"
fi
INIT_HUB_ARG=()
if [ -f "${RUN_AC}/latest.pt" ]; then
  INIT_HUB_ARG=(--init-ckpt "${RUN_AC}/latest.pt")
fi
setsid env OMP_NUM_THREADS=2 PYTHONPATH=/home/ubuntu/xsr/python/xsr \
  /home/ubuntu/jsr/.venv/bin/python -m xsr.streamsync_hub \
    --host 0.0.0.0 --port 8765 --http-port 8766 \
    --outer-lr 0.8 --outer-momentum 0.2 --scale-mode sqrt_k --max-lag 6 \
    --out "${RUN_AC}" --save-every-syncs 150 \
    "${INIT_HUB_ARG[@]}" \
  >> "${XSR_DATA}/logs/streamsync_hub.log" 2>&1 < /dev/null &
sleep 3

echo "[4gpu] 4. Stage seed checkpoint on xbabe1 if starting fresh ${CACHE_NAME} run..."
INIT_W_ARG=""
if [ ! -f "${RUN_AC}/latest.pt" ] && [ -f "${INIT_AC}" ]; then
  rsync -a "${INIT_AC}" xbabe1:/dev/shm/xsr/seed_best_release.pt
  INIT_W_ARG="--init-weights /dev/shm/xsr/seed_best_release.pt"
fi

echo "[4gpu] 5. Launch xbabe1 (RTX 4090, rank 1/3) first to seed hub..."
ssh -n -f xbabe1 "setsid env OMP_NUM_THREADS=8 PYTHONPATH=/dev/shm/xsr/repo/python/xsr \
  \"\$HOME/jsr/.venv/bin/python\" -m xsr.train_acoustic \
    --preset XSR_S_MR \
    --splits ${SPLITS} \
    --parquet-root \"\$HOME/jsr-data/corpora/librispeech/hf_parquet/all\" \
    --mfa /dev/shm/xsr/mfa_phones_train960_v1.npz \
    --cache-dir /dev/shm/xsr/cache/${CACHE_NAME} \
    --out /dev/shm/xsr/runs/acoustic_xbabe1 \
    ${INIT_W_ARG} \
    --steps 150000 --warmup 500 --lr 2.5e-4 --sync-lr-from-hub \
    --batch-seconds 450.0 --max-batch-size 84 \
    --device cuda --amp-dtype bf16 \
    --streamsync-hub 192.168.68.54:8765 --streamsync-worker-id xbabe1-4090 \
    --streamsync-frags 4 --streamsync-h-frag 8 \
    --worker-rank 1 --worker-world 3 \
    --jsr-critic-ckpt /dev/shm/xsr/jsr_critic/model-00100000.pt \
    --jsr-tokenizer /dev/shm/xsr/jsr_critic/librispeech_train_bpe1024.model \
    --jsr-ctc-weight 0.05 --jsr-feat-weight 0.05 --jsr-start 0 --jsr-ramp 100 \
    --prosody-ss-prob 0.30 --prosody-ss-start 200 \
    --mcr-weight 0.5 --mcr-start 0 \
    --hard-uids /dev/shm/xsr/hard_uids.json --hard-mix-ratio 0.25 \
    --log-every 50 --save-every 50000 --keep-last 1 \
  > /dev/shm/xsr/runs/acoustic_xbabe1/worker.log 2>&1 < /dev/null &"

echo "[4gpu]   Waiting for xbabe1 to initialize hub..."
for _ in $(seq 1 30); do
  if curl -sf http://127.0.0.1:8766/status | grep -q '"initialized": true'; then
    break
  fi
  sleep 2
done

echo "[4gpu] 6. Join xbabe2 (RTX 3090, rank 2/3) & xbabe4 (M3 Ultra, rank 0/3) into initialized hub..."
ssh -n -f xbabe2 "setsid env OMP_NUM_THREADS=8 PYTHONPATH=/dev/shm/xsr/repo/python/xsr \
  \"\$HOME/jsr/.venv/bin/python\" -m xsr.train_acoustic \
    --preset XSR_S_MR \
    --splits ${SPLITS} \
    --parquet-root \"\$HOME/jsr-data/corpora/librispeech/hf_parquet/all\" \
    --mfa /dev/shm/xsr/mfa_phones_train960_v1.npz \
    --cache-dir /dev/shm/xsr/cache/${CACHE_NAME} \
    --out /dev/shm/xsr/runs/acoustic_xbabe2 \
    --steps 150000 --warmup 500 --lr 2.5e-4 --sync-lr-from-hub \
    --batch-seconds 360.0 --max-batch-size 68 \
    --device cuda --amp-dtype bf16 \
    --streamsync-hub 192.168.68.54:8765 --streamsync-worker-id xbabe2-3090 \
    --streamsync-frags 4 --streamsync-h-frag 8 \
    --worker-rank 2 --worker-world 3 \
    --jsr-critic-ckpt /dev/shm/xsr/jsr_critic/model-00100000.pt \
    --jsr-tokenizer /dev/shm/xsr/jsr_critic/librispeech_train_bpe1024.model \
    --jsr-ctc-weight 0.05 --jsr-feat-weight 0.05 --jsr-start 0 --jsr-ramp 100 \
    --prosody-ss-prob 0.30 --prosody-ss-start 200 \
    --mcr-weight 0.5 --mcr-start 0 \
    --hard-uids /dev/shm/xsr/hard_uids.json --hard-mix-ratio 0.25 \
    --log-every 50 --save-every 50000 --keep-last 1 \
  > /dev/shm/xsr/runs/acoustic_xbabe2/worker.log 2>&1 < /dev/null &"

ssh -n -f xbabe4 "nohup env OMP_NUM_THREADS=8 PYTHONPATH=\"\$HOME/xsr-work/repo/python/xsr\" \
  \"\$HOME/venvs/evr/bin/python\" -m xsr.train_acoustic \
    --preset XSR_S_MR \
    --splits ${SPLITS} \
    --parquet-root \"\$HOME/jsr-train/data/corpora/librispeech/hf_parquet/all\" \
    --mfa \"\$HOME/xsr-work/mfa_phones_train960_v1.npz\" \
    --cache-dir \"\$HOME/xsr-work/cache/${CACHE_NAME}\" \
    --out \"\$HOME/xsr-work/runs/acoustic_s_mr_${CACHE_NAME}\" \
    --steps 150000 --warmup 500 --lr 2.5e-4 --sync-lr-from-hub \
    --batch-seconds 160.0 --max-batch-size 32 \
    --device mps --amp-dtype bf16 \
    --streamsync-hub 192.168.68.54:8765 --streamsync-worker-id xbabe4-m3ultra \
    --streamsync-frags 4 --streamsync-h-frag 8 \
    --worker-rank 0 --worker-world 3 \
    --jsr-critic-ckpt \"\$HOME/xsr-work/jsr_critic/model-00100000.pt\" \
    --jsr-tokenizer \"\$HOME/xsr-work/jsr_critic/librispeech_train_bpe1024.model\" \
    --jsr-ctc-weight 0.05 --jsr-feat-weight 0.05 --jsr-start 0 --jsr-ramp 100 \
    --prosody-ss-prob 0.30 --prosody-ss-start 200 \
    --mcr-weight 0.5 --mcr-start 0 \
    --hard-uids \"\$HOME/xsr-work/hard_uids.json\" --hard-mix-ratio 0.25 \
    --log-every 25 --save-every 5000 --keep-last 2 \
  > \"\$HOME/xsr-work/runs/acoustic_s_mr_${CACHE_NAME}/worker.log\" 2>&1 < /dev/null &"

if [ "${SKIP_VOCOS:-0}" != "1" ]; then
  echo "[4gpu] 7. Launch Stage 1 VOCOS_M_LA2 (20ms lookahead + MR-STFT + averaged GAN) on xbabe3 RTX 3090..."
  VOC_RES=()
  if [ -f "${RUN_VOC}/latest.pt" ]; then
    VOC_RES=(--resume "${RUN_VOC}/latest.pt")
  fi
  setsid env OMP_NUM_THREADS=8 PYTHONPATH=/home/ubuntu/xsr/python/xsr \
    /home/ubuntu/jsr/.venv/bin/python -m xsr.train_vocoder \
      --preset VOCOS_M_LA2 \
      --splits ${SPLITS} \
      --parquet-root "${JSR_DATA}/corpora/librispeech/hf_parquet/all" \
      --cmvn "${CACHE_DIR}/global_cmvn.npz" \
      --out "${RUN_VOC}" \
      "${VOC_RES[@]}" \
      --steps 200000 --batch-size 48 --crop-frames 128 --lr 2.5e-4 \
      --mel-weight 45.0 --mr-stft-weight 15.0 --fm-weight 2.0 --bal-weight 0.10 \
      --adv-start 2000 --log-every 100 --save-every 2000 --keep-last 3 \
      --device cuda \
    >> "${XSR_DATA}/logs/vocos_xbabe3.log" 2>&1 < /dev/null &
fi

echo "[4gpu] 8. Launch Calibrated Dual-Oracle Eval Daemon..."
setsid env MAX_UTTS=50 WHISPER_MODEL=small.en POLL_SEC=60 \
  /home/ubuntu/xsr/scripts/fleet_eval_daemon.sh "${RUN_AC}" "${RUN_VOC}" "${CACHE_DIR}" \
  >> "${XSR_DATA}/logs/eval_daemon.log" 2>&1 < /dev/null &

echo "[4gpu] HARDENED 4-GPU FLEET + VOCOS_M_LA2 + CALIBRATED DUAL-ORACLE EVAL LIVE!"
