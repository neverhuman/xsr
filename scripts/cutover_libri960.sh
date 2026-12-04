#!/usr/bin/env bash
# Zero-touch background cutover: waits for xbabe0 to finish building `/dev/shm/xsr/cache/libri960_v1`,
# pulls it to `/mnt/xbabe3-external/xsr/cache/libri960_v1`, and cleanly promotes the 3 acoustic GPU
# workers + StreamSync Hub onto full 960h (`train.clean.100 + train.clean.360 + train.other.500`)
# preserving speaker embeddings 0..1171 verbatim (and leaving VOCOS_M_LA2 running uninterrupted!).
set -euo pipefail

XSR_DATA="${XSR_DATA:-/mnt/xbabe3-external/xsr}"
DST="${XSR_DATA}/cache/libri960_v1"
echo "[cutover960] Watching xbabe0:/dev/shm/xsr/cache/libri960_v1/speakers.json..."
while true; do
  if ssh -o ConnectTimeout=5 xbabe0 '[ -f /dev/shm/xsr/cache/libri960_v1/speakers.json ] && [ -f /dev/shm/xsr/cache/libri960_v1/f0_energy.npz ]' 2>/dev/null; then
    break
  fi
  sleep 30
done

echo "[cutover960] libri960_v1 READY on xbabe0! Syncing to ${DST}..."
mkdir -p "${DST}"
rsync -a xbabe0:/dev/shm/xsr/cache/libri960_v1/ "${DST}/"
ls -lh "${DST}"

# Pick freshest clean acoustic seed checkpoint
SEED_CKPT="${XSR_DATA}/runs/acoustic_s_mr_v1_hardened/best_release.pt"
if [ ! -f "${SEED_CKPT}" ]; then
  SEED_CKPT="${XSR_DATA}/runs/acoustic_s_mr_v1_hardened/latest.pt"
fi
if [ ! -f "${SEED_CKPT}" ]; then
  SEED_CKPT="${XSR_DATA}/runs/acoustic_s_mr_libri460/best_release.pt"
fi
echo "[cutover960] Cutting over acoustic fleet to libri960_v1 seeded from ${SEED_CKPT} (keeping VOCOS_M_LA2 running!)..."

# Stop acoustic workers + hub + eval daemon (NOT train_vocoder!)
ssh xbabe1 'pkill -TERM -f "[x]sr\.train_acoustic" 2>/dev/null || true'
ssh xbabe2 'pkill -TERM -f "[x]sr\.train_acoustic" 2>/dev/null || true'
ssh xbabe4 'pkill -TERM -f "[x]sr\.train_acoustic" 2>/dev/null || true'
pkill -TERM -f '[x]sr\.streamsync_hub' 2>/dev/null || true
pkill -TERM -f '[f]leet_eval_daemon' 2>/dev/null || true
sleep 4

# Keep existing VOCOS_M_LA2 running by passing SKIP_VOCOS=1
SKIP_VOCOS=1 CACHE_NAME=libri960_v1 SPLITS="train.clean.100 train.clean.360 train.other.500" \
  RUN_VOC="${XSR_DATA}/runs/vocos_m_la2_libri460_v1" \
  INIT_AC="${SEED_CKPT}" \
  /home/ubuntu/xsr/scripts/launch_4gpu_fleet.sh
echo "[cutover960] DONE — full 960h acoustic fleet live!"
