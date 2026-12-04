#!/usr/bin/env bash
# Launch full 4-GPU Dedicated XSR Fleet (Policy A) with zero lost progress:
#   - xbabe3 RTX 3090  : Stage 1 VOCOS_S (resumed from latest.pt, batch_size=64, keep-last=3)
#   - xbabe3 CPU       : Live XSR-StreamSync Hub (:8765 TCP / :8766 HTTP, kept running or resumed!)
#   - xbabe1 RTX 4090  : Stage 2 XSR_S_MR + JsrAsrCritic + MCR-TTS -> hub (worker-rank 1/3)
#   - xbabe2 RTX 3090  : Stage 2 XSR_S_MR + JsrAsrCritic + MCR-TTS -> hub (worker-rank 2/3)
#   - xbabe4 M3 Ultra  : Stage 2 XSR_S_MR + JsrAsrCritic + MCR-TTS -> hub (worker-rank 0/3, 100% dedicated!)
#   - xbabe3 Idle CPUs : Fixed Continuous Dual-Oracle (isosyll v5 + faster-whisper) 12-Detector Eval Daemon
set -euo pipefail

XSR_DATA="/mnt/xbabe3-external/xsr"
JSR_DATA="/mnt/xbabe3-external/jsr"
RUN_VOC="${XSR_DATA}/runs/vocos_s_libri460"
RUN_AC="${XSR_DATA}/runs/acoustic_s_mr_libri460"
mkdir -p "${RUN_VOC}" "${RUN_AC}" "${XSR_DATA}/evals" "${XSR_DATA}/logs"

echo "[4gpu] 1. Ensure jope is stopped on xbabe1/xbabe2/xbabe4 and GPUs are free..."
ssh xbabe1 "pkill -TERM -f '[j]ope\.distributed' 2>/dev/null || true"
ssh xbabe2 "pkill -TERM -f '[j]ope\.distributed' 2>/dev/null || true"
ssh xbabe4 "pkill -TERM -f '[j]ope\.distributed' 2>/dev/null || true"
sleep 4
ssh xbabe1 "pkill -KILL -f '[j]ope\.distributed' 2>/dev/null || true; nvidia-smi --query-gpu=name,memory.used,memory.free --format=csv,noheader"
ssh xbabe2 "pkill -KILL -f '[j]ope\.distributed' 2>/dev/null || true; nvidia-smi --query-gpu=name,memory.used,memory.free --format=csv,noheader"

echo "[4gpu] 2. Sync latest xsr Python code + JSR Critic (235 MB) into /dev/shm RAM tmpfs on xbabe1 & xbabe2..."
ssh xbabe1 "mkdir -p /dev/shm/xsr/jsr_critic /dev/shm/xsr/runs/acoustic_xbabe1 /dev/shm/xsr/repo/python" &
S1=$!
ssh xbabe2 "mkdir -p /dev/shm/xsr/jsr_critic /dev/shm/xsr/runs/acoustic_xbabe2 /dev/shm/xsr/repo/python" &
S2=$!
wait $S1 $S2
rsync -a --exclude '__pycache__' /home/ubuntu/xsr/python/ xbabe1:/dev/shm/xsr/repo/python/ &
P1=$!
rsync -a --exclude '__pycache__' /home/ubuntu/xsr/python/ xbabe2:/dev/shm/xsr/repo/python/ &
P2=$!
rsync -a "${JSR_DATA}/runs/train/D2_S_960h/model-00100000.pt" "${JSR_DATA}/tokenizers/librispeech_train_bpe1024.model" xbabe1:/dev/shm/xsr/jsr_critic/ &
C1=$!
rsync -a "${JSR_DATA}/runs/train/D2_S_960h/model-00100000.pt" "${JSR_DATA}/tokenizers/librispeech_train_bpe1024.model" xbabe2:/dev/shm/xsr/jsr_critic/ &
C2=$!
wait $P1 $P2 $C1 $C2

echo "[4gpu] 3. Verify XSR-StreamSync Hub on xbabe3:8765/:8766 (keep live, or resume if down)..."
if ! curl -sf http://127.0.0.1:8766/status >/dev/null 2>&1; then
  INIT_ARG=()
  if [ -f "${RUN_AC}/latest.pt" ]; then
    INIT_ARG=(--init-ckpt "${RUN_AC}/latest.pt")
  fi
  setsid env OMP_NUM_THREADS=2 PYTHONPATH=/home/ubuntu/xsr/python/xsr \
    /home/ubuntu/jsr/.venv/bin/python -m xsr.streamsync_hub \
      --host 0.0.0.0 --port 8765 --http-port 8766 \
      --outer-lr 0.8 --outer-momentum 0.2 --scale-mode sqrt_k --max-lag 6 \
      --out "${RUN_AC}" --save-every-syncs 150 \
      "${INIT_ARG[@]}" \
    >> "${XSR_DATA}/logs/streamsync_hub.log" 2>&1 < /dev/null &
  sleep 2
fi

echo "[4gpu] 4. Join xbabe1 (RTX 4090) & xbabe2 (RTX 3090) into LIVE XSR-StreamSync Hub..."
# IMPORTANT: run pkill in a separate SSH call before launching setsid so pkill -f never matches its own SSH shell!
ssh xbabe1 'pkill -f "[f]leet_gpu_watcher|[x]sr\.train_acoustic" 2>/dev/null || true'
ssh xbabe2 'pkill -f "[f]leet_gpu_watcher|[x]sr\.train_acoustic" 2>/dev/null || true'
sleep 2

ssh -n -f xbabe1 'setsid env OMP_NUM_THREADS=8 PYTHONPATH=/dev/shm/xsr/repo/python/xsr \
  "$HOME/jsr/.venv/bin/python" -m xsr.train_acoustic \
    --preset XSR_S_MR \
    --parquet-root "$HOME/jsr-data/corpora/librispeech/hf_parquet/all" \
    --mfa /dev/shm/xsr/mfa_phones_train960_v1.npz \
    --cache-dir /dev/shm/xsr/cache/libri460_v1 \
    --out /dev/shm/xsr/runs/acoustic_xbabe1 \
    --steps 150000 --warmup 200 --lr 5e-4 \
    --batch-seconds 450.0 --max-batch-size 84 \
    --device cuda --amp-dtype bf16 \
    --streamsync-hub 192.168.68.54:8765 --streamsync-worker-id xbabe1-4090 \
    --streamsync-frags 4 --streamsync-h-frag 8 \
    --worker-rank 1 --worker-world 3 \
    --jsr-critic-ckpt /dev/shm/xsr/jsr_critic/model-00100000.pt \
    --jsr-tokenizer /dev/shm/xsr/jsr_critic/librispeech_train_bpe1024.model \
    --jsr-ctc-weight 0.10 --jsr-feat-weight 0.05 --jsr-start 0 --jsr-ramp 100 \
    --mcr-weight 0.5 --mcr-start 0 \
    --log-every 50 --save-every 50000 --keep-last 1 \
  > /dev/shm/xsr/runs/acoustic_xbabe1/worker.log 2>&1 < /dev/null &'

ssh -n -f xbabe2 'setsid env OMP_NUM_THREADS=8 PYTHONPATH=/dev/shm/xsr/repo/python/xsr \
  "$HOME/jsr/.venv/bin/python" -m xsr.train_acoustic \
    --preset XSR_S_MR \
    --parquet-root "$HOME/jsr-data/corpora/librispeech/hf_parquet/all" \
    --mfa /dev/shm/xsr/mfa_phones_train960_v1.npz \
    --cache-dir /dev/shm/xsr/cache/libri460_v1 \
    --out /dev/shm/xsr/runs/acoustic_xbabe2 \
    --steps 150000 --warmup 200 --lr 5e-4 \
    --batch-seconds 360.0 --max-batch-size 68 \
    --device cuda --amp-dtype bf16 \
    --streamsync-hub 192.168.68.54:8765 --streamsync-worker-id xbabe2-3090 \
    --streamsync-frags 4 --streamsync-h-frag 8 \
    --worker-rank 2 --worker-world 3 \
    --jsr-critic-ckpt /dev/shm/xsr/jsr_critic/model-00100000.pt \
    --jsr-tokenizer /dev/shm/xsr/jsr_critic/librispeech_train_bpe1024.model \
    --jsr-ctc-weight 0.10 --jsr-feat-weight 0.05 --jsr-start 0 --jsr-ramp 100 \
    --mcr-weight 0.5 --mcr-start 0 \
    --log-every 50 --save-every 50000 --keep-last 1 \
  > /dev/shm/xsr/runs/acoustic_xbabe2/worker.log 2>&1 < /dev/null &'

echo "[4gpu] 5. Upgrade VOCOS_S on xbabe3 RTX 3090 to batch_size=64 (resuming cleanly from latest.pt)..."
pkill -TERM -f '[x]sr\.train_vocoder' 2>/dev/null || true
sleep 3
setsid env OMP_NUM_THREADS=8 PYTHONPATH=/home/ubuntu/xsr/python/xsr \
  /home/ubuntu/jsr/.venv/bin/python -m xsr.train_vocoder \
    --preset VOCOS_S \
    --parquet-root "${JSR_DATA}/corpora/librispeech/hf_parquet/all" \
    --cmvn "${XSR_DATA}/cache/libri460_v1/global_cmvn.npz" \
    --out "${RUN_VOC}" \
    --resume "${RUN_VOC}/latest.pt" \
    --steps 200000 --batch-size 64 --crop-frames 128 --lr 2.5e-4 \
    --adv-start 2000 --log-every 100 --save-every 2000 --keep-last 3 \
    --device cuda \
  >> "${XSR_DATA}/logs/vocos_xbabe3.log" 2>&1 < /dev/null &

echo "[4gpu] 6. Restart fixed Dual-Oracle Eval Daemon (scores hub_sync_0001400+ immediately!)..."
pkill -f '[f]leet_eval_daemon' 2>/dev/null || true
sleep 1
setsid env MAX_UTTS=50 WHISPER_MODEL=small.en POLL_SEC=60 \
  /home/ubuntu/xsr/scripts/fleet_eval_daemon.sh "${RUN_AC}" "${RUN_VOC}" "${XSR_DATA}/cache/libri460_v1" \
  >> "${XSR_DATA}/logs/eval_daemon.log" 2>&1 < /dev/null &

echo "[4gpu] ALL 4 GPUs + FIXED DUAL-ORACLE EVAL DAEMON LIVE!"
