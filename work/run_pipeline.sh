#!/usr/bin/env bash
# Autonomous convergence pipeline: wait for current run -> eval it -> launch long roundtrip run.
set -uo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
cd work
RES=/tmp/pipeline_results.log
echo "=== pipeline start $(date +%H:%M:%S) ===" >> "$RES"

# 1) wait for any in-flight eval-aware run to finish
while pgrep -f train_eval_aware >/dev/null; do sleep 30; done
echo "[$(date +%H:%M:%S)] ea_fast finished" >> "$RES"

# 2) evaluate ea_fast at 8/6/4-bit (distortion + real archive bytes) — D3 sensitivity
cp ckpt/ea_fast.pt /tmp/ea_fast_snap.pt
for B in 8 6 4; do
  echo "--- ea_fast @ ${B}-bit ---" >> "$RES"
  python dev_eval.py --ckpt /tmp/ea_fast_snap.pt --bits-w "$B" --subset 600 2>/dev/null \
    | grep -E "posenet|SCORE" >> "$RES"
done

# 3) launch the long roundtrip convergence run, warm-started from ea_fast
echo "[$(date +%H:%M:%S)] launching ea_long (12000 steps, roundtrip, warm-start)" >> "$RES"
nohup python -u train_eval_aware.py --init ckpt/ea_fast.pt --steps 12000 --warmup 0 \
  --roundtrip --batch 12 --bf16 --lr 1.2e-3 --w-seg 1.0 --w-pose 0.05 --w-recon 0.005 \
  --save-every 1000 --tag ea_long > /tmp/train_ea_long.log 2>&1 &
echo "[$(date +%H:%M:%S)] ea_long PID $! -> /tmp/train_ea_long.log" >> "$RES"
echo "=== pipeline handoff done ===" >> "$RES"
