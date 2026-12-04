#!/usr/bin/env bash
# Sync `/dev/shm/xsr/cache/libri960_v1` from xbabe0 -> `/mnt/xbabe3-external/xsr/cache/libri960_v1`,
# populate the valid 40-speaker stratified `dev_panel.json` + 25-prompt `adversarial_panel.json`,
# and cleanly cut over the acoustic GPU fleet onto full 960h (preserving VOCOS_M_LA2 on xbabe3!).
set -euo pipefail

XSR_DATA="${XSR_DATA:-/mnt/xbabe3-external/xsr}"
DST="${XSR_DATA}/cache/libri960_v1"
SRC_460="${XSR_DATA}/cache/libri460_v1"
echo "[cutover960] Checking xbabe0:/dev/shm/xsr/cache/libri960_v1/..."
while true; do
  if ssh -o ConnectTimeout=5 xbabe0 '[ -f /dev/shm/xsr/cache/libri960_v1/speakers.json ] && [ -f /dev/shm/xsr/cache/libri960_v1/f0_energy.npz ]' 2>/dev/null; then
    break
  fi
  sleep 30
done

echo "[cutover960] libri960_v1 READY on xbabe0! Syncing to ${DST}..."
mkdir -p "${DST}"
rsync -a xbabe0:/dev/shm/xsr/cache/libri960_v1/ "${DST}/"

# xbabe0 lacks validation.clean parquet, so copy the verified 40-speaker dev_panel + adversarial_panel!
if [ ! -s "${DST}/dev_panel.json" ] || [ "$(wc -c < "${DST}/dev_panel.json")" -lt 100 ]; then
  cp "${SRC_460}/dev_panel.json" "${DST}/dev_panel.json"
  echo "[cutover960] Copied 40-speaker dev_panel.json from libri460_v1"
fi
if [ -f "${SRC_460}/adversarial_panel.json" ]; then
  cp "${SRC_460}/adversarial_panel.json" "${DST}/adversarial_panel.json"
fi
ls -lh "${DST}"

# Pick freshest clean acoustic seed checkpoint
SEED_CKPT="${SEED_CKPT:-${XSR_DATA}/runs/acoustic_s_mr_v1_hardened/best_release.pt}"
if [ ! -f "${SEED_CKPT}" ]; then
  SEED_CKPT="${XSR_DATA}/runs/acoustic_s_mr_v1_hardened/latest.pt"
fi
if [ ! -f "${SEED_CKPT}" ]; then
  SEED_CKPT="${XSR_DATA}/runs/acoustic_s_mr_libri460/best_release.pt"
fi
echo "[cutover960] Cutting over acoustic fleet to libri960_v1 seeded from ${SEED_CKPT} (keeping VOCOS_M_LA2 running!)..."

# Stop acoustic workers + hub + eval daemon (NEVER touch train_vocoder!)
ssh xbabe1 'pkill -TERM -f "[x]sr\.train_(acoustic|closed_loop)" 2>/dev/null || true'
ssh xbabe2 'pkill -TERM -f "[x]sr\.train_(acoustic|closed_loop)" 2>/dev/null || true'
ssh xbabe4 'pkill -TERM -f "[x]sr\.train_(acoustic|closed_loop)" 2>/dev/null || true'
pkill -TERM -f '[x]sr\.streamsync_hub' 2>/dev/null || true
pkill -TERM -f '[f]leet_eval_daemon' 2>/dev/null || true
sleep 4

if [ "${USE_CLOSED_LOOP:-0}" = "1" ]; then
  SKIP_VOCOS=1 CACHE_NAME=libri960_v1 SPLITS="train.clean.100 train.clean.360 train.other.500" \
    RUN_VOC="${XSR_DATA}/runs/vocos_m_la2_libri460_v1" \
    INIT_AC="${SEED_CKPT}" \
    /home/ubuntu/xsr/scripts/launch_closed_loop.sh
else
  SKIP_VOCOS=1 CACHE_NAME=libri960_v1 SPLITS="train.clean.100 train.clean.360 train.other.500" \
    RUN_VOC="${XSR_DATA}/runs/vocos_m_la2_libri460_v1" \
    INIT_AC="${SEED_CKPT}" \
    /home/ubuntu/xsr/scripts/launch_4gpu_fleet.sh
fi
echo "[cutover960] DONE — full 960h acoustic fleet live!"
