#!/usr/bin/env bash
# Launch FULL-COMPUTE 5-Node Stage 3A/3B Closed-Loop `XSR <-> JSR` Fleet across xbabe0-xbabe4:
#   - xbabe0 128-core  : 8-Way Parallel isosyll + 96-worker xsr Hard-Utterance Miner (~100 cores, auto-pushes hard_uids.json!)
#   - xbabe1 RTX 4090  : Stage 3A/3B Closed-Loop (420s / B<=72 / cl=6 / 6-worker async prefetch / TF32+BF16)
#   - xbabe2 RTX 3090  : Stage 3A/3B Closed-Loop (340s / B<=56 / cl=5 / 6-worker async prefetch / TF32+BF16)
#   - xbabe4 M3 Ultra  : Stage 3A/3B Closed-Loop (320s / B<=48 / cl=4 / 4-worker async prefetch / 80c GPU + 512GB unified RAM)
#   - xbabe3 RTX 3090  : Stage 1 VOCOS_M_LA2 (UNTOUCHED, 100% GPU / 341W!)
#   - xbabe3 128-core  : Hardened StreamSync Hub (:8765/:8766) + 16-worker Parallel Dual-Oracle Eval Daemon
set -euo pipefail

XSR_DATA="${XSR_DATA:-/mnt/xbabe3-external/xsr}"
JSR_DATA="${JSR_DATA:-/mnt/xbabe3-external/jsr}"
CACHE_NAME="${CACHE_NAME:-libri960_v1}"
SPLITS="${SPLITS:-train.clean.100 train.clean.360 train.other.500}"
CACHE_DIR="${XSR_DATA}/cache/${CACHE_NAME}"
RUN_VOC="${RUN_VOC:-${XSR_DATA}/runs/vocos_m_la2_libri460_v1}"
RUN_AC="${RUN_AC:-${XSR_DATA}/runs/acoustic_s_mr_closedloop_${CACHE_NAME}}"
INIT_AC="${INIT_AC:-${XSR_DATA}/runs/acoustic_s_mr_v1_hardened/latest.pt}"
VOC_FROZEN="${VOC_FROZEN:-${XSR_DATA}/runs/vocos_s_libri460/latest.pt}"
HARD_UIDS="${HARD_UIDS:-${XSR_DATA}/cache/hard_uids.json}"
QAT_FLAG="${QAT_FLAG:-}"
LR="${LR:-8.0e-5}"
RESET_RUN="${RESET_RUN:-0}"

mkdir -p "${RUN_VOC}" "${XSR_DATA}/evals" "${XSR_DATA}/logs"

if [ ! -f "${VOC_FROZEN}" ]; then
  echo "[closed-loop] FATAL: VOC_FROZEN vocoder checkpoint does not exist: ${VOC_FROZEN}" >&2
  exit 1
fi

echo "[closed-loop] 1. Stop previous acoustic workers, hub, eval daemon & old xbabe0 miner (NEVER touch VOCOS_M_LA2!)..."
ssh xbabe0 'pkill -TERM -f "[x]sr\.mine_hard_utts" 2>/dev/null || true'
ssh xbabe1 'pkill -TERM -f "[x]sr\.train_(acoustic|closed_loop)" 2>/dev/null || true'
ssh xbabe2 'pkill -TERM -f "[x]sr\.train_(acoustic|closed_loop)" 2>/dev/null || true'
ssh xbabe4 'pkill -TERM -f "[x]sr\.train_(acoustic|closed_loop)" 2>/dev/null || true'
pkill -TERM -f '[x]sr\.streamsync_hub' 2>/dev/null || true
pkill -TERM -f '[f]leet_eval_daemon' 2>/dev/null || true
sleep 3
ssh xbabe1 'pkill -KILL -f "[x]sr\.train_(acoustic|closed_loop)" 2>/dev/null || true'
ssh xbabe2 'pkill -KILL -f "[x]sr\.train_(acoustic|closed_loop)" 2>/dev/null || true'
ssh xbabe4 'pkill -KILL -f "[x]sr\.train_(acoustic|closed_loop)" 2>/dev/null || true'
pkill -KILL -f '[x]sr\.streamsync_hub' 2>/dev/null || true
pkill -KILL -f '[f]leet_eval_daemon' 2>/dev/null || true
for _ in $(seq 1 10); do
  if ! curl -sf http://127.0.0.1:8766/status >/dev/null 2>&1; then
    break
  fi
  sleep 1
done

# Reset AFTER stopping old hub so old hub's SIGTERM flush can never recreate latest.pt!
if [ "${RESET_RUN}" = "1" ]; then
  echo "[closed-loop] RESET_RUN=1: clearing ${RUN_AC} cleanly AFTER hub stopped..."
  rm -rf "${RUN_AC}"
fi
mkdir -p "${RUN_AC}"

# Fail-fast immutable seed snapshot so rolling --keep-last pruning can NEVER silently cause random init!
SEED_SNAPSHOT="${RUN_AC}/seed_init_snapshot.pt"
if [ ! -f "${RUN_AC}/latest.pt" ]; then
  if [ ! -f "${INIT_AC}" ]; then
    echo "[closed-loop] FATAL: INIT_AC seed checkpoint does not exist: ${INIT_AC}" >&2
    exit 1
  fi
  cp "${INIT_AC}" "${SEED_SNAPSHOT}"
  echo "[closed-loop] Snapshotted immutable seed: ${INIT_AC} -> ${SEED_SNAPSHOT} ($(du -h "${SEED_SNAPSHOT}" | cut -f1))"
fi

echo "[closed-loop] 2. Sync xsr Python code + ${CACHE_NAME} cache + JSR BPE-4096 + frozen Vocos + hard_uids across xbabe0/1/2/4..."
ssh xbabe0 "mkdir -p /dev/shm/xsr/repo/python /dev/shm/xsr/miner" &
ssh xbabe1 "mkdir -p /dev/shm/xsr/jsr_critic /dev/shm/xsr/runs/closedloop_xbabe1 /dev/shm/xsr/repo/python /dev/shm/xsr/cache/${CACHE_NAME}" &
ssh xbabe2 "mkdir -p /dev/shm/xsr/jsr_critic /dev/shm/xsr/runs/closedloop_xbabe2 /dev/shm/xsr/repo/python /dev/shm/xsr/cache/${CACHE_NAME}" &
ssh xbabe4 "mkdir -p ~/xsr-work/jsr_critic ~/xsr-work/runs/closedloop_${CACHE_NAME} ~/xsr-work/repo/python ~/xsr-work/cache/${CACHE_NAME}" &
wait

rsync -a --exclude '__pycache__' /home/ubuntu/xsr/python/ xbabe0:/dev/shm/xsr/repo/python/ &
rsync -a --exclude '__pycache__' /home/ubuntu/xsr/python/ xbabe1:/dev/shm/xsr/repo/python/ &
rsync -a --exclude '__pycache__' /home/ubuntu/xsr/python/ xbabe2:/dev/shm/xsr/repo/python/ &
rsync -a --exclude '__pycache__' /home/ubuntu/xsr/python/ xbabe4:~/xsr-work/repo/python/ &
rsync -a "${CACHE_DIR}/" "xbabe1:/dev/shm/xsr/cache/${CACHE_NAME}/" &
rsync -a "${CACHE_DIR}/" "xbabe2:/dev/shm/xsr/cache/${CACHE_NAME}/" &
rsync -a "${CACHE_DIR}/" "xbabe4:~/xsr-work/cache/${CACHE_NAME}/" &
rsync -a "${JSR_DATA}/tokenizers/librispeech_train_bpe4096.model" xbabe1:/dev/shm/xsr/jsr_critic/ &
rsync -a "${JSR_DATA}/tokenizers/librispeech_train_bpe4096.model" xbabe2:/dev/shm/xsr/jsr_critic/ &
rsync -a "${JSR_DATA}/tokenizers/librispeech_train_bpe4096.model" xbabe4:~/xsr-work/jsr_critic/ &
rsync -a "${VOC_FROZEN}" xbabe1:/dev/shm/xsr/vocoder_frozen.pt &
rsync -a "${VOC_FROZEN}" xbabe2:/dev/shm/xsr/vocoder_frozen.pt &
rsync -a "${VOC_FROZEN}" xbabe4:~/xsr-work/vocoder_frozen.pt &
wait

if [ -f "${HARD_UIDS}" ]; then
  rsync -a "${HARD_UIDS}" xbabe1:/dev/shm/xsr/hard_uids.json &
  rsync -a "${HARD_UIDS}" xbabe2:/dev/shm/xsr/hard_uids.json &
  rsync -a "${HARD_UIDS}" xbabe4:~/xsr-work/hard_uids.json &
  wait
fi

echo "[closed-loop] 3. Start hardened XSR-StreamSync Hub on xbabe3:8765/:8766..."
INIT_HUB_ARG=()
if [ -f "${RUN_AC}/latest.pt" ]; then
  INIT_HUB_ARG=(--init-ckpt "${RUN_AC}/latest.pt")
fi
setsid env OMP_NUM_THREADS=4 PYTHONPATH=/home/ubuntu/xsr/python/xsr \
  /home/ubuntu/jsr/.venv/bin/python -m xsr.streamsync_hub \
    --host 0.0.0.0 --port 8765 --http-port 8766 \
    --outer-lr 0.7 --outer-momentum 0.2 --scale-mode sqrt_k --max-lag 6 \
    --out "${RUN_AC}" --save-every-syncs 100 \
    "${INIT_HUB_ARG[@]}" \
  >> "${XSR_DATA}/logs/streamsync_hub.log" 2>&1 < /dev/null &
sleep 3

INIT_W_ARG=""
if [ ! -f "${RUN_AC}/latest.pt" ]; then
  rsync -a "${SEED_SNAPSHOT}" xbabe1:/dev/shm/xsr/seed_closedloop.pt
  INIT_W_ARG="--init-weights /dev/shm/xsr/seed_closedloop.pt"
fi

echo "[closed-loop] 4. Launch xbabe1 (RTX 4090 24GB/480W, 6-thread prefetch, 420s/B<=72/cl=6) first to seed hub..."
ssh -n -f xbabe1 "setsid env OMP_NUM_THREADS=8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=/dev/shm/xsr/repo/python/xsr \
  \"\$HOME/jsr/.venv/bin/python\" -m xsr.train_closed_loop \
    --preset XSR_S_MR \
    --splits ${SPLITS} \
    --parquet-root \"\$HOME/jsr-data/corpora/librispeech/hf_parquet/all\" \
    --mfa /dev/shm/xsr/mfa_phones_train960_v1.npz \
    --cache-dir /dev/shm/xsr/cache/${CACHE_NAME} \
    --vocoder-ckpt /dev/shm/xsr/vocoder_frozen.pt \
    --jsr-critic-ckpt /dev/shm/xsr/jsr_critic/model-00100000.pt \
    --jsr-ctc-tok /dev/shm/xsr/jsr_critic/librispeech_train_bpe1024.model \
    --jsr-rnnt-tok /dev/shm/xsr/jsr_critic/librispeech_train_bpe4096.model \
    --hard-uids /dev/shm/xsr/hard_uids.json --hard-mix-ratio 0.25 \
    --out /dev/shm/xsr/runs/closedloop_xbabe1 \
    ${INIT_W_ARG} ${QAT_FLAG} \
    --steps 60000 --warmup 200 --lr ${LR} \
    --batch-seconds 420.0 --max-batch-size 72 --prefetch-workers 6 \
    --cl-every 2 --cl-max-utts 6 --cl-max-frames 650 \
    --mwer-weight 0.08 --rnnt-weight 0.04 --ctc-weight 0.03 --feat-weight 0.05 --len-ratio-weight 0.50 --mwer-beam 4 \
    --device cuda --amp-dtype bf16 \
    --streamsync-hub 192.168.68.54:8765 --streamsync-worker-id xbabe1-4090-cl \
    --streamsync-frags 4 --streamsync-h-frag 8 \
    --worker-rank 1 --worker-world 3 \
    --log-every 20 --save-every 50000 --keep-last 1 \
  > /dev/shm/xsr/runs/closedloop_xbabe1/worker.log 2>&1 < /dev/null &"

echo "[closed-loop]   Waiting for xbabe1 to initialize hub..."
for _ in $(seq 1 45); do
  if curl -sf http://127.0.0.1:8766/status | grep -q '"initialized": true'; then
    break
  fi
  sleep 2
done

echo "[closed-loop] 5. Join xbabe2 (RTX 3090 24GB/350W, 340s/B<=56/cl=5) & xbabe4 (M3 Ultra 80c/512GB, 320s/B<=48/cl=4)..."
ssh -n -f xbabe2 "setsid env OMP_NUM_THREADS=8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=/dev/shm/xsr/repo/python/xsr \
  \"\$HOME/jsr/.venv/bin/python\" -m xsr.train_closed_loop \
    --preset XSR_S_MR \
    --splits ${SPLITS} \
    --parquet-root \"\$HOME/jsr-data/corpora/librispeech/hf_parquet/all\" \
    --mfa /dev/shm/xsr/mfa_phones_train960_v1.npz \
    --cache-dir /dev/shm/xsr/cache/${CACHE_NAME} \
    --vocoder-ckpt /dev/shm/xsr/vocoder_frozen.pt \
    --jsr-critic-ckpt /dev/shm/xsr/jsr_critic/model-00100000.pt \
    --jsr-ctc-tok /dev/shm/xsr/jsr_critic/librispeech_train_bpe1024.model \
    --jsr-rnnt-tok /dev/shm/xsr/jsr_critic/librispeech_train_bpe4096.model \
    --hard-uids /dev/shm/xsr/hard_uids.json --hard-mix-ratio 0.25 \
    --out /dev/shm/xsr/runs/closedloop_xbabe2 \
    ${QAT_FLAG} \
    --steps 60000 --warmup 200 --lr ${LR} \
    --batch-seconds 340.0 --max-batch-size 56 --prefetch-workers 6 \
    --cl-every 2 --cl-max-utts 5 --cl-max-frames 650 \
    --mwer-weight 0.08 --rnnt-weight 0.04 --ctc-weight 0.03 --feat-weight 0.05 --len-ratio-weight 0.50 --mwer-beam 4 \
    --device cuda --amp-dtype bf16 \
    --streamsync-hub 192.168.68.54:8765 --streamsync-worker-id xbabe2-3090-cl \
    --streamsync-frags 4 --streamsync-h-frag 8 \
    --worker-rank 2 --worker-world 3 \
    --log-every 20 --save-every 50000 --keep-last 1 \
  > /dev/shm/xsr/runs/closedloop_xbabe2/worker.log 2>&1 < /dev/null &"

ssh -n -f xbabe4 "nohup env OMP_NUM_THREADS=8 PYTHONPATH=\"\$HOME/xsr-work/repo/python/xsr\" \
  \"\$HOME/venvs/evr/bin/python\" -m xsr.train_closed_loop \
    --preset XSR_S_MR \
    --splits ${SPLITS} \
    --parquet-root \"\$HOME/jsr-train/data/corpora/librispeech/hf_parquet/all\" \
    --mfa \"\$HOME/xsr-work/mfa_phones_train960_v1.npz\" \
    --cache-dir \"\$HOME/xsr-work/cache/${CACHE_NAME}\" \
    --vocoder-ckpt \"\$HOME/xsr-work/vocoder_frozen.pt\" \
    --jsr-critic-ckpt \"\$HOME/xsr-work/jsr_critic/model-00100000.pt\" \
    --jsr-ctc-tok \"\$HOME/xsr-work/jsr_critic/librispeech_train_bpe1024.model\" \
    --jsr-rnnt-tok \"\$HOME/xsr-work/jsr_critic/librispeech_train_bpe4096.model\" \
    --hard-uids \"\$HOME/xsr-work/hard_uids.json\" --hard-mix-ratio 0.25 \
    --out \"\$HOME/xsr-work/runs/closedloop_${CACHE_NAME}\" \
    ${QAT_FLAG} \
    --steps 60000 --warmup 200 --lr ${LR} \
    --batch-seconds 320.0 --max-batch-size 48 --prefetch-workers 4 \
    --cl-every 2 --cl-max-utts 4 --cl-max-frames 600 \
    --mwer-weight 0.08 --rnnt-weight 0.04 --ctc-weight 0.03 --feat-weight 0.05 --len-ratio-weight 0.50 --mwer-beam 4 \
    --device mps --amp-dtype bf16 \
    --streamsync-hub 192.168.68.54:8765 --streamsync-worker-id xbabe4-m3ultra-cl \
    --streamsync-frags 4 --streamsync-h-frag 8 \
    --worker-rank 0 --worker-world 3 \
    --log-every 15 --save-every 5000 --keep-last 2 \
  > \"\$HOME/xsr-work/runs/closedloop_${CACHE_NAME}/worker.log\" 2>&1 < /dev/null &"

echo "[closed-loop] 6. Launch 128-Core 8-Way Parallel Hard-Utterance Miner on xbabe0 (auto-pushes hard_uids.json)..."
ssh -n -f xbabe0 "setsid env OMP_NUM_THREADS=1 PYTHONPATH=/dev/shm/xsr/repo/python/xsr \
  python3 -m xsr.mine_hard_utts \
    --bundle /dev/shm/xsr/bundles/latest_int8 \
    --xsr-bin /dev/shm/xsr/bin/xsr \
    --isosyll-bin /dev/shm/xsr/isosyll/isosyll-v5.0.0-x86_64-linux/bin/isosyll \
    --isosyll-model /dev/shm/xsr/isosyll/model/isosyll-model \
    --parquet-root \"\$HOME/jsr-data/corpora/librispeech/hf_parquet/all\" \
    --out /dev/shm/xsr/miner/hard_uids.json \
    --sample-utts 1500 --workers 96 --isosyll-procs 8 --isosyll-threads 12 --loop-sec 180 \
    --pull-bundle xbabe3:/mnt/xbabe3-external/xsr/bundles/latest_int8/ \
    --push-targets xbabe3:/mnt/xbabe3-external/xsr/cache/hard_uids.json xbabe1:/dev/shm/xsr/hard_uids.json xbabe2:/dev/shm/xsr/hard_uids.json \
  >> /dev/shm/xsr/miner/miner.log 2>&1 < /dev/null &"

echo "[closed-loop] 7. Launch 16-Worker Parallel Dual-Oracle Eval Daemon on xbabe3..."
setsid env MAX_UTTS=50 WHISPER_MODEL=small.en POLL_SEC=60 \
  /home/ubuntu/xsr/scripts/fleet_eval_daemon.sh "${RUN_AC}" "${RUN_VOC}" "${CACHE_DIR}" \
  >> "${XSR_DATA}/logs/eval_daemon.log" 2>&1 < /dev/null &
sleep 2

echo "[closed-loop] FULL-COMPUTE 5-NODE CLOSED-LOOP XSR <-> JSR FLEET LIVE!"
