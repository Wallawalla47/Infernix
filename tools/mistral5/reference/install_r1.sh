#!/bin/bash
# Install Mistral's vLLM fork for R1 (docs/maintainer/mistral5_nano-design.md §14.4) into $R1_ROOT/venv, in WSL
# Ubuntu, from the fork's precompiled upstream base wheel (no CUDA build).
#
# usage: install_r1.sh FORK_SOURCE_DIR
#   FORK_SOURCE_DIR: a clone of the fork at the pinned commit (16916ca8d880553d3fa46e40715654c1b6d2f2c3).
#   R1_ROOT (default ~/nemochonk) receives fork/ (a copy of the source) and venv/.
#
# torch 2.14.0+cu130 comes from the PyTorch cu130 index. The audio/video extras the text model does not use
# (torchaudio, torchcodec, PyNvVideoCodec) are left out: the cu130 index lacks the pinned torchaudio. torchvision is
# taken at the index's own cu130 build, and runai-model-streamer is added because the fork's loader imports it.
set -euo pipefail
SOURCE=$1
ROOT=${R1_ROOT:-$HOME/nemochonk}
mkdir -p "$ROOT"
cd "$ROOT"
[ -d fork ] || cp -r "$SOURCE" fork
[ -d venv ] || python3 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip uv
cd fork
uv pip install -r requirements/build/cuda.txt 'setuptools-rust>=1.9.0,<1.14' --torch-backend=cu130
VLLM_USE_PRECOMPILED=1 \
VLLM_PRECOMPILED_WHEEL_COMMIT=5443de9e975463966b139b7d0432f074b3f0cfc2 \
  uv pip install -e . --no-build-isolation --no-deps
grep -v -E '^(torch|torchaudio|torchvision|torchcodec|PyNvVideoCodec)\b|^-r ' requirements/cuda.txt > "$ROOT/cuda-text.txt"
uv pip install -r requirements/common.txt -r "$ROOT/cuda-text.txt" 'torch==2.14.0' torchvision \
  'runai-model-streamer[s3,gcs]' --torch-backend=cu130 --index-strategy unsafe-best-match
python -c "import torch, vllm, mistral_common; print('torch', torch.__version__, 'cuda', torch.version.cuda, torch.cuda.get_device_name(0)); print('mistral_common', mistral_common.__version__)"
du -sh "$ROOT/venv"
