#!/usr/bin/env bash
# Builds the `bevfusion` conda env inside WSL2 (Ubuntu 22.04), no sudo needed: gcc and CUDA come from conda.
# Run from WSL: bash project/code/envs/setup_bevfusion.sh    (re-running skips the steps that are already done)
set -euo pipefail

CONDA_DIR=$HOME/miniforge3                     # user-level conda install
ENV_NAME=bevfusion
MMDET3D_DIR=$HOME/src/mmdetection3d            # mmdet3d 1.x source, needed for projects/BEVFusion
CUDA_LABEL=nvidia/label/cuda-11.8.0            # CUDA 11.8: supports Ada (sm_89) and matches the torch cu118 wheels
TORCH_ARCH=8.9                                 # RTX 4070 Ti SUPER

# 1. Miniforge
if [ ! -d "$CONDA_DIR" ]; then
  wget -q https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh -O /tmp/miniforge.sh
  bash /tmp/miniforge.sh -b -p "$CONDA_DIR"; rm /tmp/miniforge.sh
fi
source "$CONDA_DIR/etc/profile.d/conda.sh"

# 2. Env with Python, compiler and CUDA toolkit (nvcc + headers for compiling the BEVFusion ops)
if ! conda env list | grep -q "^$ENV_NAME "; then
  conda create -y -n $ENV_NAME python=3.10
  conda install -y -n $ENV_NAME -c conda-forge "gxx_linux-64=11" "gcc_linux-64=11"
  conda install -y -n $ENV_NAME -c $CUDA_LABEL cuda-toolkit
fi
set +u; conda activate $ENV_NAME; set -u          # conda's compiler activate scripts read unset variables
export CUDA_HOME=$CONDA_PREFIX TORCH_CUDA_ARCH_LIST=$TORCH_ARCH

# 3. PyTorch 2.1 + OpenMMLab 2.x stack (mmcv 2.1.0 has prebuilt wheels for torch 2.1 / cu118)
pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu118
pip install "numpy<2" "setuptools==69.5.1" openmim mmengine==0.10.4   # setuptools >=64 for editable installs, <70 keeps pkg_resources
pip install mmcv==2.1.0 -f https://download.openmmlab.com/mmcv/dist/cu118/torch2.1.0/index.html
pip install mmdet==3.2.0 nuscenes-devkit spconv-cu118   # spconv: the checkpoint stores sparse-conv weights in its layout

# 4. mmdetection3d from source, then compile the BEVFusion CUDA ops
if [ ! -d "$MMDET3D_DIR" ]; then
  mkdir -p "$(dirname "$MMDET3D_DIR")"; git clone https://github.com/open-mmlab/mmdetection3d.git "$MMDET3D_DIR"
fi
cd "$MMDET3D_DIR"; pip install --no-build-isolation -v -e .   # build against the installed torch
python projects/BEVFusion/setup.py develop

# 5. Sanity check
python -c "import torch, mmcv, mmdet, mmdet3d; print('torch', torch.__version__, '| cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0), '| mmcv', mmcv.__version__, '| mmdet', mmdet.__version__, '| mmdet3d', mmdet3d.__version__)"
python -c "import torch; from projects.BEVFusion.bevfusion.ops import bev_pool, Voxelization; v = Voxelization([0.075, 0.075, 0.2], [-54, -54, -5, 54, 54, 3], 10, 120000); out = v(torch.rand(1000, 5, device='cuda') * 20); print('BEVFusion ops OK on GPU, voxels:', tuple(out[0].shape))"
