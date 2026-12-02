#!/usr/bin/env bash
# Run every Degradation condition that applies to one model, one run_eval.sh call each (skips runs already logged).
# Usage (inside WSL):  bash run_all.sh <model key> [nusc_root]      model key: see MODELS below
#   e.g. bash run_all.sh centerpoint
# Single-sensor models only get the conditions on their own sensor: the other conditions leave their input unchanged.
set -uo pipefail
CODE_DIR=$(cd "$(dirname "$0")" && pwd); ROOT=${2:-~/data/nuscenes}
CK=~/checkpoints
ALL="clean points_drop_70 points_drop_80 points_drop_90 depth_0.1 depth_0.3 depth_0.5 calib_1deg calib_3deg blur_6px blur_13px no_lidar no_camera"
LIDAR="clean points_drop_70 points_drop_80 points_drop_90 depth_0.1 depth_0.3 depth_0.5 no_lidar"
CAMERA="clean calib_1deg calib_3deg blur_6px blur_13px no_camera"

case $1 in   # model key -> display name | checkpoint | config | conditions
  bevfusion)    NAME="BEVFusion"; CKPT=$CK/bevfusion_lidar-cam_voxel0075_second_secfpn_8xb4-cyclic-20e_nus-3d-5239b1af.pth
                CONFIG=bevfusion_eval.py; CONDS=$ALL ;;
  bevfusion_ft) NAME="BEVFusion fine-tuned (no dropout)"; CKPT=$(ls ~/runs/ft_control/iter_*.pth | sort -V | tail -1)
                CONFIG=bevfusion_eval.py; CONDS=$ALL ;;
  bevfusion_md) NAME="BEVFusion + Modality Dropout"; CKPT=$(ls ~/runs/ft_md/iter_*.pth | sort -V | tail -1)
                CONFIG=bevfusion_eval.py; CONDS=$ALL ;;
  bevfusion_lidar) NAME="BEVFusion LiDAR-only"; CKPT=$CK/bevfusion_lidar_voxel0075_second_secfpn_8xb4-cyclic-20e_nus-3d-2628f933.pth
                CONFIG=bevfusion_lidar_eval.py; CONDS=$LIDAR ;;
  centerpoint)  NAME="CenterPoint"; CKPT=$CK/centerpoint_0075voxel_second_secfpn_circlenms_4x8_cyclic_20e_nus_20220810_011659-04cb3a3b.pth
                CONFIG=centerpoint_eval.py; CONDS=$LIDAR ;;
  petr)         NAME="PETR"; CKPT=$CK/petr_vovnet_gridmask_p4_800x320-e2191752.pth; CONFIG=petr_eval.py; CONDS=$CAMERA ;;
  *) echo "unknown model key: $1"; exit 1 ;;
esac

SPLIT=$([[ $ROOT == *mini* ]] && echo mini_val || echo val)
echo "$NAME: $(basename "$CKPT")"
for COND in $CONDS; do
  if grep -qF "[$NAME | $COND | seed 67] $SPLIT " "$CODE_DIR/results/results.log" 2>/dev/null; then echo "skip $COND (logged)"; continue; fi
  bash "$CODE_DIR/run_eval.sh" "$NAME" "$CKPT" "$ROOT" "$COND" "$CONFIG" || echo "FAILED $NAME $COND (see ~/runs)"
done
