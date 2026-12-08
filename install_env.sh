#!/usr/bin/env bash
set -euo pipefail

# Optional CUDA 12.6 setup. For other systems, use the installation guide in README.md.

ENV_NAME=openrtag
PY_VER=3.12
TORCH_VER=2.8.0
TORCHVISION_VER=0.23.0
TORCHAUDIO_VER=2.8.0
CUDA_TAG=cu126

# 1. Create and activate environment
# conda create -n ${ENV_NAME} python=${PY_VER} -y
# source "$(conda info --base)/etc/profile.d/conda.sh"
# conda activate ${ENV_NAME}

# 2. Base dependencies
python -m pip install --upgrade pip
pip install numpy pandas scipy scikit-learn pyyaml tqdm tensorboard matplotlib networkx

# 3. Install the selected PyTorch CUDA build
pip install torch==${TORCH_VER} torchvision==${TORCHVISION_VER} torchaudio==${TORCHAUDIO_VER} \
  --index-url https://download.pytorch.org/whl/${CUDA_TAG}

# 4. Install PyG core packages matching torch/cuda ABI
pip install torch_geometric
pip install torch_scatter torch_sparse torch_cluster torch_spline_conv \
  -f https://data.pyg.org/whl/torch-${TORCH_VER}+${CUDA_TAG}.html

# 5. Quick validation
python - <<'CHECK'
import torch
print('torch:', torch.__version__)
print('torch cuda runtime:', torch.version.cuda)
print('cuda available:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('device:', torch.cuda.get_device_name(0))
    print('capability:', torch.cuda.get_device_capability(0))
    print('supported arch list:', torch.cuda.get_arch_list())
CHECK
