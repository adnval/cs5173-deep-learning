#!/usr/bin/env bash
# Fine-tune the public BEVFusion checkpoint with Modality Dropout on the nuScenes train split we have.
# Usage (inside WSL):  bash run_finetune.sh <nusc_root> <epochs> <work_dir> [extra tools/train.py args]
#   e.g. bash run_finetune.sh ~/data/nuscenes/ 3 ~/runs/finetune_md
# Env: FREEZE_IMG=1 freezes the Swin image backbone (if 16 GB is not enough).
set -euo pipefail
CODE_DIR=$(cd "$(dirname "$0")" && pwd)
export NUSC_ROOT=$(realpath "$1")/ EPOCHS=$2; WORK_DIR=$3
export LOAD_FROM=${LOAD_FROM:-~/checkpoints/bevfusion_lidar-cam_voxel0075_second_secfpn_8xb4-cyclic-20e_nus-3d-5239b1af.pth}
mkdir -p "$WORK_DIR"

source ~/miniforge3/etc/profile.d/conda.sh; set +u; conda activate bevfusion; set -u
cd ~/src/mmdetection3d
export PYTHONPATH=$CODE_DIR:${PYTHONPATH:-}
python tools/train.py "$CODE_DIR/configs/bevfusion_modality_dropout.py" --work-dir "$WORK_DIR" "${@:4}" 2>&1 | tee "$WORK_DIR/train.log"
