#!/usr/bin/env bash
# Print live XSR fleet status & red-alert health checks across xbabe0-xbabe4.
set -euo pipefail
XSR_DATA="${XSR_DATA:-/mnt/xbabe3-external/xsr}"

echo "=== 1. Live GPU & Memory Status ==="
nvidia-smi --query-gpu=name,memory.used,memory.free,utilization.gpu,power.draw --format=csv,noheader | sed 's/^/  xbabe3: /'
ssh -o ConnectTimeout=4 xbabe1 "nvidia-smi --query-gpu=name,memory.used,memory.free,utilization.gpu,power.draw --format=csv,noheader | sed 's/^/  xbabe1: /'" 2>/dev/null || true
ssh -o ConnectTimeout=4 xbabe2 "nvidia-smi --query-gpu=name,memory.used,memory.free,utilization.gpu,power.draw --format=csv,noheader | sed 's/^/  xbabe2: /'" 2>/dev/null || true
ssh -o ConnectTimeout=4 xbabe4 "ps aux | grep '[t]rain_acoustic' | awk '{print \"  xbabe4: M3 Ultra MPS cpu=\"\$3\"% mem=\"\$4\"%\"}' | head -n 1" 2>/dev/null || true

echo "=== 2. XSR-StreamSync Hub (:8766/status) & Watchdog ==="
HUB_JSON="$(curl -sf http://127.0.0.1:8766/status || true)"
if [ -z "${HUB_JSON}" ]; then
  echo "  [ALERT] XSR-StreamSync Hub NOT REACHABLE!"
else
  echo "${HUB_JSON}"
  python3 -c '
import json, sys, time
d = json.loads(sys.stdin.read())
now = time.time()
aw = d.get("active_workers", 0)
if aw < 3:
    print(f"  [ALERT] active_workers={aw} < 3!")
for wid, st in d.get("workers", {}).items():
    age = now - st.get("last_seen", 0)
    if age > 180:
        print(f"  [ALERT] worker {wid} stale for {age:.0f}s!")
' <<< "${HUB_JSON}"
fi

echo "=== 3. Stage 1 Vocoder (xbabe3 RTX 3090) — Last 4 Logs ==="
tail -n 4 "${XSR_DATA}/logs/vocos_xbabe3.log" 2>/dev/null || true

echo "=== 4. Stage 2 Acoustic Workers — Last 2 Logs Each ==="
echo "  -- xbabe1 --"
ssh -o ConnectTimeout=4 xbabe1 "tail -n 2 /dev/shm/xsr/runs/acoustic_xbabe1/worker.log 2>/dev/null" || true
echo "  -- xbabe2 --"
ssh -o ConnectTimeout=4 xbabe2 "tail -n 2 /dev/shm/xsr/runs/acoustic_xbabe2/worker.log 2>/dev/null" || true
echo "  -- xbabe4 --"
ssh -o ConnectTimeout=4 xbabe4 "tail -n 2 ~/xsr-work/runs/acoustic_s_mr_libri960/worker.log ~/xsr-work/runs/acoustic_s_mr_libri460/worker.log 2>/dev/null | tail -n 2" || true

echo "=== 5. Dual-Oracle (isosyll v5 + faster-whisper) & 12-Detector Scoreboard ==="
if [ -f "${XSR_DATA}/evals/scoreboard.jsonl" ]; then
  tail -n 6 "${XSR_DATA}/evals/scoreboard.jsonl"
else
  echo "  (awaiting first checkpoint; eval daemon tail:)"
  tail -n 4 "${XSR_DATA}/logs/eval_daemon.log" 2>/dev/null || true
fi
