#!/bin/bash
# A stone is seated by hand in its slot and the controller is still in MANUAL: save that pose as the slot.
# Usage: teach_slot.sh plan_143
REPO="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$REPO"
PY="${PAVING_PY:-python3}"          # environment with requests, numpy, opencv, ifm3dpy (robot + camera)
ML="${PAVING_ML_PY:-$PY}"           # environment that also has PyTorch, Grounding DINO and SAM 2 (camera pick)
export HF_HUB_DISABLE_PROGRESS_BARS=1
PYTHONPATH=src $PY -s -m paving.place_teach teach "$1"
