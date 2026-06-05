#!/usr/bin/env bash
# After the frame-0 bias selector validates: run frame-1 segnet selector (stacks on f0),
# build the combined submission, CPU-eval it. Selectors force-exit (no teardown hang).
set -uo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
R=/tmp/segnet_stack.log
echo "=== segnet stack $(date +%H:%M:%S) ===" > "$R"
ROUNDTRIP="${1:-}"   # pass --roundtrip for exact-axis optimization
python -u work/selector_seg.py $ROUNDTRIP >> "$R" 2>&1
echo "[$(date +%H:%M:%S)] segnet selector done" >> "$R"
python work/build_combined.py 2>&1 | grep -E "archive|rate" >> "$R"
bash evaluate.sh --submission-dir ./submissions/goal001_combined --device cpu > /tmp/eval_combined.log 2>&1
echo "[$(date +%H:%M:%S)] === goal001_combined CPU score ===" >> "$R"
grep -E "PoseNet Distortion|SegNet Distortion|Final score" /tmp/eval_combined.log >> "$R"
echo "DONE" >> "$R"
