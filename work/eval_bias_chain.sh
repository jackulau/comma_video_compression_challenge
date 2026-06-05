#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
R=/tmp/bias_chain.log
echo "=== chain start $(date +%H:%M:%S) ===" > "$R"
while pgrep -f selector_cpu >/dev/null; do sleep 20; done
echo "[$(date +%H:%M:%S)] selector_cpu done" >> "$R"
tail -3 /tmp/sel_cpu.log | grep -E "base posenet|sqrt" >> "$R" 2>/dev/null || true
python work/build_sel_submission.py base/selector_choices_cpu.npy runtime_sel/inflate_bias.py goal001_bias 2>&1 | grep -E "archive|rate" >> "$R"
bash evaluate.sh --submission-dir ./submissions/goal001_bias --device cpu > /tmp/eval_bias.log 2>&1
echo "[$(date +%H:%M:%S)] === goal001_bias CPU score ===" >> "$R"
grep -E "PoseNet Distortion|SegNet Distortion|Final score" /tmp/eval_bias.log >> "$R"
echo "DONE" >> "$R"
