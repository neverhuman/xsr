#!/usr/bin/env bash
# 4-Host Distributed Local-NVMe Cache Builder for LibriSpeech clean-460 (`libri460_v1`).
# Uses idle CPUs on xbabe1, xbabe2, and xbabe4 (M3 Ultra) reading their local NVMe parquet shards,
# then pulls partial stats to xbabe3 and merges losslessly into /mnt/xbabe3-external/xsr/cache/libri460_v1.
# Strictly caps workers per host to respect coexistence with `jope` (<= 85% host load).
set -euo pipefail

XSR_ROOT="${XSR_ROOT:-/home/ubuntu/xsr}"
XSR_DATA="${XSR_DATA:-/mnt/xbabe3-external/xsr}"
JSR_DATA="${JSR_DATA:-/mnt/xbabe3-external/jsr}"
OUT_DIR="${1:-${XSR_DATA}/cache/libri460_v1}"
SPLITS="${SPLITS:-train.clean.100 train.clean.360}"
MFA_LOCAL="${JSR_DATA}/h48-latency/data/mfa_train960_v1/mfa_phones_train960_v1.npz"

PART_ROOT="${XSR_DATA}/cache/_parts_libri460"
mkdir -p "${PART_ROOT}" "${OUT_DIR}"

echo "[fleet_prep] Launching 3-host parallel local-NVMe cache prep for splits: ${SPLITS}"
echo "[fleet_prep]   shard 0/3 -> xbabe1 (local NVMe, 32 workers)"
echo "[fleet_prep]   shard 1/3 -> xbabe2 (local NVMe, 32 workers)"
echo "[fleet_prep]   shard 2/3 -> xbabe4 (M3 Ultra NVMe, 24 workers)"

ssh xbabe1 "OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  PYTHONPATH=/dev/shm/xsr/repo/python/xsr \
  ~/jsr/.venv/bin/python -m xsr.prep_cache \
    --splits ${SPLITS} \
    --parquet-root ~/jsr-data/corpora/librispeech/hf_parquet/all \
    --mfa /dev/shm/xsr/mfa_phones_train960_v1.npz \
    --out /dev/shm/xsr/part_0 \
    --workers 32 --shard-mod 3 --shard-rem 0" > "${PART_ROOT}/xbabe1.log" 2>&1 &
PID1=$!

ssh xbabe2 "OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  PYTHONPATH=/dev/shm/xsr/repo/python/xsr \
  ~/jsr/.venv/bin/python -m xsr.prep_cache \
    --splits ${SPLITS} \
    --parquet-root ~/jsr-data/corpora/librispeech/hf_parquet/all \
    --mfa /dev/shm/xsr/mfa_phones_train960_v1.npz \
    --out /dev/shm/xsr/part_1 \
    --workers 32 --shard-mod 3 --shard-rem 1" > "${PART_ROOT}/xbabe2.log" 2>&1 &
PID2=$!

ssh xbabe4 "OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  PYTHONPATH=~/xsr-work/repo/python/xsr \
  ~/venvs/evr/bin/python -m xsr.prep_cache \
    --splits ${SPLITS} \
    --parquet-root ~/jsr-train/data/corpora/librispeech/hf_parquet/all \
    --mfa ~/xsr-work/mfa_phones_train960_v1.npz \
    --out ~/xsr-work/part_2 \
    --workers 24 --shard-mod 3 --shard-rem 2" > "${PART_ROOT}/xbabe4.log" 2>&1 &
PID4=$!

FAIL=0
wait "${PID1}" || { echo "[fleet_prep] xbabe1 FAILED:"; tail -n 20 "${PART_ROOT}/xbabe1.log"; FAIL=1; }
wait "${PID2}" || { echo "[fleet_prep] xbabe2 FAILED:"; tail -n 20 "${PART_ROOT}/xbabe2.log"; FAIL=1; }
wait "${PID4}" || { echo "[fleet_prep] xbabe4 FAILED:"; tail -n 20 "${PART_ROOT}/xbabe4.log"; FAIL=1; }
if [ "${FAIL}" -ne 0 ]; then
  exit 1
fi

echo "[fleet_prep] All 3 remote shards completed! Syncing partials back to xbabe3..."
rm -rf "${PART_ROOT}/part_0" "${PART_ROOT}/part_1" "${PART_ROOT}/part_2"
mkdir -p "${PART_ROOT}/part_0" "${PART_ROOT}/part_1" "${PART_ROOT}/part_2"
rsync -a xbabe1:/dev/shm/xsr/part_0/ "${PART_ROOT}/part_0/" &
R1=$!
rsync -a xbabe2:/dev/shm/xsr/part_1/ "${PART_ROOT}/part_1/" &
R2=$!
rsync -a xbabe4:~/xsr-work/part_2/ "${PART_ROOT}/part_2/" &
R4=$!
wait "${R1}" "${R2}" "${R4}"

echo "[fleet_prep] Merging partials into ${OUT_DIR}..."
PYTHONPATH="${XSR_ROOT}/python/xsr" /home/ubuntu/jsr/.venv/bin/python -m xsr.prep_cache \
  --merge "${PART_ROOT}/part_0" "${PART_ROOT}/part_1" "${PART_ROOT}/part_2" \
  --parquet-root "${JSR_DATA}/corpora/librispeech/hf_parquet/all" \
  --out "${OUT_DIR}"

echo "[fleet_prep] Distributing merged cache to xbabe4, xbabe1, xbabe2..."
rsync -a "${OUT_DIR}/" xbabe4:~/xsr-work/cache/libri460_v1/ &
D4=$!
rsync -a "${OUT_DIR}/" xbabe1:/dev/shm/xsr/cache/libri460_v1/ &
D1=$!
rsync -a "${OUT_DIR}/" xbabe2:/dev/shm/xsr/cache/libri460_v1/ &
D2=$!
wait "${D4}" "${D1}" "${D2}"
ssh xbabe1 "rm -rf /dev/shm/xsr/part_0" || true
ssh xbabe2 "rm -rf /dev/shm/xsr/part_1" || true
echo "[fleet_prep] DONE! libri460_v1 ready on all training hosts."
