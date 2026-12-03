#!/usr/bin/env bash
# Print live XSR fleet status: GPUs, XSR-StreamSync Hub, VOCOS_S & XSR_S_MR losses, Dual-Oracle WER scoreboard.
set -euo pipefail
XSR_DATA="${XSR_DATA:-/mnt/xbabe3-external/xsr}"

echo "=== 1. Live GPU & Memory Status ==="
nvidia-smi --query-gpu=name,memory.used,memory.free,utilization.gpu --format=csv,noheader | sed 's/^/  xbabe3: /'
ssh xbabe1 "nvidia-smi --query-gpu=name,memory.used,memory.free,utilization.gpu --format=csv,noheader | sed 's/^/  xbabe1: /'" 2>/dev/null || true
ssh xbabe2 "nvidia-smi --query-gpu=name,memory.used,memory.free,utilization.gpu --format=csv,noheader | sed 's/^/  xbabe2: /'" 2>/dev/null || true

echo "=== 2. XSR-StreamSync Hub (:8766/status) ==="
curl -s http://127.0.0.1:8766/status || echo "  (hub not reachable)"
echo ""

echo "=== 3. Stage 1 VOCOS_S (xbabe3 RTX 3090) — Last 5 Logs ==="
tail -n 5 "${XSR_DATA}/logs/vocos_xbabe3.log" 2>/dev/null || true

echo "=== 4. Stage 2 XSR_S_MR + JsrAsrCritic (xbabe4 M3 Ultra MPS) — Last 5 Logs ==="
ssh xbabe4 "tail -n 5 ~/xsr-work/runs/acoustic_s_mr_libri460/worker.log 2>/dev/null" || true

echo "=== 5. Dual-Oracle (isosyll v5 + faster-whisper) & 12-Detector Scoreboard ==="
if [ -f "${XSR_DATA}/evals/scoreboard.jsonl" ]; then
  tail -n 8 "${XSR_DATA}/evals/scoreboard.jsonl"
else
  echo "  (awaiting first checkpoint; eval daemon tail:)"
  tail -n 4 "${XSR_DATA}/logs/eval_daemon.log" 2>/dev/null || true
fi
