#!/bin/bash
# Lay plan slots with stones the wrist camera picks from the pile. Slots listed in S go in with the guarded slide
# (open sides per slot, +1/-1 along the robot base x/y); the others go straight down. A set-down that touches
# something is seated by hand and saved. Usage: row.sh demo [START]   (START = stones already laid)
REPO="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$REPO"
PY="${PAVING_PY:-python3}"          # environment with requests, numpy, opencv, ifm3dpy (robot + camera)
ML="${PAVING_ML_PY:-$PY}"           # environment that also has PyTorch, Grounding DINO and SAM 2 (camera pick)
export HF_HUB_DISABLE_PROGRESS_BARS=1
case $1 in
  # From a cleared bed: eleven upright stones first (each leans half a side on the one before), then the lying ones
  # between them, straight down: the spacer ribs on the stone sides stop a stone sliding along laid neighbours.
  demo) L=plan_143,plan_145,plan_147,plan_156,plan_158,plan_160,plan_171,plan_169,plan_178,plan_182,plan_180
        L=$L,plan_144,plan_146,plan_148,plan_157,plan_159,plan_168,plan_170,plan_172,plan_179,plan_181,plan_183,plan_190,plan_192
        S="143:1,-1;145:1,-1;147:1,-1;156:1,0;158:1,0;160:1,0;171:1,0;169:1,0;178:1,0;182:1,0;180:1,0";;
  *) echo "usage: row.sh demo [START]"; exit 1;;
esac
n=$(echo $L | tr "," "\n" | wc -l); start=${2:-0}
bash "$(dirname "$0")/cam_wait.sh" || exit 1
$PY -s scripts/paving.py setup start 2>&1 | tail -1          # program pointer to PavingMain and start; never press Play
$ML -s -u scripts/paving.py row row_pick plan_x -n $n --start $start --place-list $L \
  --placer mixed --open-sides "$S" --pick-from-camera --picker depth-first --real --confirm none --held-check ask
