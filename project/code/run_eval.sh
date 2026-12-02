#!/usr/bin/env bash
# Evaluate one BEVFusion checkpoint on nuScenes val (mAP / NDS) under one Degradation condition.
# Usage (inside WSL):  bash run_eval.sh <model_name> <checkpoint.pth> <nusc_root> <condition>
#   e.g. bash run_eval.sh BEVFusion ~/checkpoints/bevfusion_....pth ~/data/nuscenes-mini/ points_drop_70
# Full log: ~/runs/<model>_<split>_<condition>/eval.log. One summary line is appended to results/results.log.
set -euo pipefail
CODE_DIR=$(cd "$(dirname "$0")" && pwd)
MODEL=$1; CKPT=$(realpath "$2"); export NUSC_ROOT=$(realpath "$3")/; export COND=$4
SPLIT=$([[ $NUSC_ROOT == *mini* ]] && echo mini_val || echo val)
RUN_DIR=~/runs/${MODEL// /_}_${SPLIT}_${COND}; mkdir -p "$RUN_DIR" "$CODE_DIR/results"

source ~/miniforge3/etc/profile.d/conda.sh; set +u; conda activate bevfusion; set -u
cd ~/src/mmdetection3d
export PYTHONPATH=$CODE_DIR:${PYTHONPATH:-}
START=$(date +%s)
python tools/test.py "$CODE_DIR/configs/bevfusion_eval.py" "$CKPT" --work-dir "$RUN_DIR" > "$RUN_DIR/eval.log" 2>&1
SECS=$(( $(date +%s) - START ))
MAP=$(grep -oE 'NuScenes/mAP: [0-9.]+' "$RUN_DIR/eval.log" | tail -1 | cut -d' ' -f2)   # mmengine's final metrics line
NDS=$(grep -oE 'NuScenes/NDS: [0-9.]+' "$RUN_DIR/eval.log" | tail -1 | cut -d' ' -f2)
N=$(grep -oE 'Epoch\(test\) \[[0-9]+/[0-9]+\]' "$RUN_DIR/eval.log" | tail -1 | grep -oE '/[0-9]+' | tr -d /)
LINE="[$MODEL | $COND | seed 67] $SPLIT ($N samples) | mAP $MAP | NDS $NDS | time ${SECS}s"
echo "$LINE" | tee -a "$CODE_DIR/results/results.log"
