#!/usr/bin/env bash
# Track ea_long convergence: dev_eval each new checkpoint, log the real score trajectory.
# Lets us catch an early plateau (re-plan the recipe) instead of grinding 12k steps blind.
set -uo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
cd work
LOG=/tmp/convergence_track.log
TAG="${1:-ea_long}"
echo "=== track $TAG start $(date +%H:%M:%S) ===" >> "$LOG"
last=""
while true; do
  ck="ckpt/${TAG}.pt"
  if [ -f "$ck" ]; then
    cur=$(stat -f '%m' "$ck" 2>/dev/null || echo 0)
    if [ "$cur" != "$last" ]; then
      last="$cur"
      cp "$ck" /tmp/track_snap.pt 2>/dev/null
      step=$(python3 -c "import torch;print(torch.load('/tmp/track_snap.pt',map_location='cpu').get('step','final'))" 2>/dev/null)
      line=$(python dev_eval.py --ckpt /tmp/track_snap.pt --bits-w 6 --subset 128 2>/dev/null | grep SCORE)
      echo "[$(date +%H:%M:%S)] $TAG step=$step  $line" >> "$LOG"
    fi
  fi
  # stop once the run is done AND we've evaluated its final save
  if ! pgrep -f "tag $TAG" >/dev/null && [ -f "$ck" ] && [ "$cur" = "$last" ]; then
    # one final eval already done above; exit after a grace check
    sleep 30
    pgrep -f "tag $TAG" >/dev/null || { echo "[$(date +%H:%M:%S)] $TAG finished, tracking done" >> "$LOG"; break; }
  fi
  sleep 120
done
