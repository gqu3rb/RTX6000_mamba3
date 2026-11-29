#!/bin/bash
#SBATCH --account=MST115278
#SBATCH --job-name=build_fht
#SBATCH --partition=8gpus
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --output=/home/m314510193/GithubMamba3Train/RTX6000_had_test/had_test/logs/build_fht_%j.log
set -euo pipefail
export CUDA_HOME=/usr/local/cuda-13.0
export PATH=$CUDA_HOME/bin:$PATH
export MAX_JOBS=12
export FAST_HADAMARD_TRANSFORM_FORCE_BUILD=TRUE
cd /home/m314510193/GithubMamba3Train/RTX6000_had_test/had_test/_build/fast-hadamard-transform
~/.conda/envs/mamba3/bin/pip install --no-build-isolation --no-deps -v . 2>&1 | tail -20
cd /
~/.conda/envs/mamba3/bin/python - <<'PY'
import torch, math
from fast_hadamard_transform.fast_hadamard_transform_interface import (
    hadamard_transform, hadamard_transform_12N, hadamard_transform_20N)
print(torch.cuda.get_device_name())
for f, d in [(hadamard_transform, 64), (hadamard_transform, 128), (hadamard_transform_12N, 768),
             (hadamard_transform_12N, 1536), (hadamard_transform_20N, 1280), (hadamard_transform_12N, 24)]:
    I = torch.eye(d, device="cuda", dtype=torch.float32)
    M = f(I, 1 / math.sqrt(d))
    print(f.__name__, d, "orthogonal err", float((M @ M.T - I).abs().max()),
          "entries +-1/sqrt(d):", bool(torch.allclose(M.abs(), torch.full_like(M, 1 / math.sqrt(d)), atol=1e-5)))
PY
