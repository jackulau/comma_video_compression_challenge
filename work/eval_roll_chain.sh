#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
R=/tmp/roll_chain.log
echo "=== roll chain $(date +%H:%M:%S) ===" > "$R"
while pgrep -f "selector_cpu" >/dev/null; do sleep 20; done
echo "[$(date +%H:%M:%S)] selector done" >> "$R"
tail -4 /tmp/sel_roll.log | grep -E "base posenet|sqrt|non-id" >> "$R" 2>/dev/null || true
python work/build_sel_submission.py base/selector_choices_cpu.npy runtime_sel/inflate_roll.py goal001_roll 2>&1 | grep -E "archive|rate" >> "$R"
bash evaluate.sh --submission-dir ./submissions/goal001_roll --device cpu > /tmp/eval_roll.log 2>&1
echo "[$(date +%H:%M:%S)] === goal001_roll CPU score ===" >> "$R"
grep -E "PoseNet Distortion|SegNet Distortion|Final score" /tmp/eval_roll.log >> "$R"
echo "DONE" >> "$R"
