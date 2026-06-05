#!/usr/bin/env bash
# Autonomous endgame: wait for ea_long -> per-pair latent polish -> package (6/4-bit)
# -> real CPU eval -> report final scores. Runs after the convergence pipeline.
set -uo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
cd work
RES=/tmp/finalize_results.log
echo "=== finalize start $(date +%H:%M:%S) ===" >> "$RES"

# 1) wait for ea_long to start, then finish
while ! [ -f ckpt/ea_long.pt ]; do sleep 60; done
echo "[$(date +%H:%M:%S)] ea_long checkpoint present" >> "$RES"
while pgrep -f "tag ea_long" >/dev/null; do sleep 120; done
echo "[$(date +%H:%M:%S)] ea_long finished" >> "$RES"

# 2) per-pair latent polish (decoder frozen, latents overfit each pair vs scored distortion)
echo "[$(date +%H:%M:%S)] per-pair polish ..." >> "$RES"
python -u train_eval_aware.py --init ckpt/ea_long.pt --freeze-decoder --roundtrip \
  --steps 3000 --batch 12 --bf16 --lr 1.5e-3 --w-seg 1.0 --w-pose 0.05 --w-recon 0.002 \
  --save-every 1000 --tag ea_polish >> "$RES" 2>&1
echo "[$(date +%H:%M:%S)] polish done" >> "$RES"

# 3) package best @6-bit and @4-bit, real CPU eval each (leaderboard axis)
for B in 6 4; do
  python pack_submission.py --ckpt ckpt/ea_polish.pt --name goal001_final_${B}b \
    --bits-w "$B" --bits-l 8 2>/dev/null | grep -E "archive|rate" >> "$RES"
  bash ../evaluate.sh --submission-dir ../submissions/goal001_final_${B}b --device cpu >/dev/null 2>&1
  echo "--- final ${B}-bit ---" >> "$RES"
  grep -E "PoseNet Distortion|SegNet Distortion|Submission file|Final score" \
    ../submissions/goal001_final_${B}b/report.txt >> "$RES" 2>/dev/null
done
echo "=== FINALIZE DONE $(date +%H:%M:%S) ===" >> "$RES"
