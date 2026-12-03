#!/usr/bin/env bash
# Launch full XSR v1.0.0 multi-host fleet training with bounded rolling checkpoints & live evals:
#   - xbabe3 RTX 3090  : Stage 1 VOCOS_S (batch=32, save-every=2000, keep-last=3)
#   - xbabe3 CPU       : XSR-StreamSync Hub (:8765 TCP / :8766 HTTP status, rolling keep-last=3)
#   - xbabe4 M3 Ultra  : Stage 2 XSR_S_MR + MCR-TTS + Differentiable JsrAsrCritic (160s batch, MPS bf16)
#   - xbabe3 Idle CPUs : Continuous Dual-Oracle (isosyll v5 + faster-whisper) 12-detector eval daemon
#   - xbabe1 & xbabe2  : Polite elastic GPU watchers (ZERO disturbance to jope)
set -euo pipefail

XSR_DATA="/mnt/xbabe3-external/xsr"
JSR_DATA="/mnt/xbabe3-external/jsr"
RUN_VOC="${XSR_DATA}/runs/vocos_s_libri460"
RUN_AC="${XSR_DATA}/runs/acoustic_s_mr_libri460"
mkdir -p "${RUN_VOC}" "${RUN_AC}" "${XSR_DATA}/evals" "${XSR_DATA}/logs"

# Bracket-trick prevents pkill -f from ever matching its own subshell!
pkill -f '[x]sr\.streamsync_hub' 2>/dev/null || true
pkill -f '[x]sr\.train_vocoder' 2>/dev/null || true
pkill -f '[f]leet_eval_daemon' 2>/dev/null || true
ssh xbabe4 "pkill -f '[x]sr\.train_acoustic' 2>/dev/null || true"
sleep 1

# 1. Stage 1 VOCOS_S on xbabe3 RTX 3090 (setsid survives parent shell exit cleanly)
setsid env OMP_NUM_THREADS=4 PYTHONPATH=/home/ubuntu/xsr/python/xsr \
  /home/ubuntu/jsr/.venv/bin/python -m xsr.train_vocoder \
    --preset VOCOS_S \
    --parquet-root "${JSR_DATA}/corpora/librispeech/hf_parquet/all" \
    --cmvn "${XSR_DATA}/cache/libri460_v1/global_cmvn.npz" \
    --out "${RUN_VOC}" \
    --steps 200000 --batch-size 32 --crop-frames 128 --lr 2e-4 \
    --adv-start 2000 --log-every 100 --save-every 2000 --keep-last 3 \
    --device cuda \
  > "${XSR_DATA}/logs/vocos_xbabe3.log" 2>&1 < /dev/null &
echo "[fleet] Launched VOCOS_S on xbabe3 RTX 3090 (PID=$!)"

# 2. XSR-StreamSync Hub on xbabe3 (:8765 raw TCP, :8766 HTTP status)
setsid env OMP_NUM_THREADS=2 PYTHONPATH=/home/ubuntu/xsr/python/xsr \
  /home/ubuntu/jsr/.venv/bin/python -m xsr.streamsync_hub \
    --host 0.0.0.0 --port 8765 --http-port 8766 \
    --outer-lr 0.8 --outer-momentum 0.2 --scale-mode sqrt_k --max-lag 4 \
    --out "${RUN_AC}" --save-every-syncs 100 \
  > "${XSR_DATA}/logs/streamsync_hub.log" 2>&1 < /dev/null &
echo "[fleet] Launched XSR-StreamSync Hub on xbabe3:8765/:8766 (PID=$!)"
sleep 2

# 3. Stage 2 XSR_S_MR + MCR-TTS + Differentiable JsrAsrCritic on xbabe4 Apple M3 Ultra MPS
# Use \$HOME inside remote quotes (never ~ after = inside env!)
ssh -n -f xbabe4 'mkdir -p "$HOME/xsr-work/runs/acoustic_s_mr_libri460" && \
  nohup env OMP_NUM_THREADS=8 PYTHONPATH="$HOME/xsr-work/repo/python/xsr" \
  "$HOME/venvs/evr/bin/python" -m xsr.train_acoustic \
    --preset XSR_S_MR \
    --parquet-root "$HOME/jsr-train/data/corpora/librispeech/hf_parquet/all" \
    --mfa "$HOME/xsr-work/mfa_phones_train960_v1.npz" \
    --cache-dir "$HOME/xsr-work/cache/libri460_v1" \
    --out "$HOME/xsr-work/runs/acoustic_s_mr_libri460" \
    --steps 150000 --warmup 2000 --lr 5e-4 \
    --batch-seconds 160.0 --max-batch-size 32 \
    --device mps --amp-dtype bf16 \
    --streamsync-hub 192.168.68.54:8765 --streamsync-worker-id xbabe4-m3ultra \
    --streamsync-frags 4 --streamsync-h-frag 8 \
    --worker-rank 0 --worker-world 4 \
    --jsr-critic-ckpt "$HOME/xsr-work/jsr_critic/model-00100000.pt" \
    --jsr-tokenizer "$HOME/xsr-work/jsr_critic/librispeech_train_bpe1024.model" \
    --jsr-ctc-weight 0.10 --jsr-feat-weight 0.05 --jsr-start 1000 --jsr-ramp 2000 \
    --mcr-weight 0.5 --mcr-start 5000 \
    --log-every 25 --save-every 2000 --keep-last 2 \
  > "$HOME/xsr-work/runs/acoustic_s_mr_libri460/worker.log" 2>&1 < /dev/null &'
echo "[fleet] Launched XSR_S_MR + JsrAsrCritic + MCR-TTS on xbabe4 Apple M3 Ultra MPS!"

# 4. Continuous Dual-Oracle (isosyll v5 + faster-whisper) 12-Detector Eval Daemon
setsid env MAX_UTTS=50 WHISPER_MODEL=small.en POLL_SEC=60 \
  /home/ubuntu/xsr/scripts/fleet_eval_daemon.sh "${RUN_AC}" "${RUN_VOC}" "${XSR_DATA}/cache/libri460_v1" \
  > "${XSR_DATA}/logs/eval_daemon.log" 2>&1 < /dev/null &
echo "[fleet] Launched Continuous Dual-Oracle Eval Daemon on xbabe3 (PID=$!)"

# 5. Polite Elastic GPU Watchers on xbabe1 & xbabe2 (ZERO disturbance to jope!)
ssh -n -f xbabe1 "pkill -f '[f]leet_gpu_watcher' 2>/dev/null || true; nohup /dev/shm/xsr/repo/scripts/fleet_gpu_watcher.sh 192.168.68.54:8765 2 4 xbabe1 > /dev/shm/xsr/watcher.log 2>&1 < /dev/null &"
ssh -n -f xbabe2 "pkill -f '[f]leet_gpu_watcher' 2>/dev/null || true; nohup /dev/shm/xsr/repo/scripts/fleet_gpu_watcher.sh 192.168.68.54:8765 3 4 xbabe2 > /dev/shm/xsr/watcher.log 2>&1 < /dev/null &"
echo "[fleet] Launched Polite Elastic GPU Watchers on xbabe1 & xbabe2!"
