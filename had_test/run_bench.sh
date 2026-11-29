#!/bin/bash
#SBATCH --account=MST115278
#SBATCH --job-name=had_bench
#SBATCH --partition=8gpus
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --output=/home/m314510193/GithubMamba3Train/RTX6000_had_test/had_test/logs/bench_%j.log
# Decode latency of the had_test experiment (see bench.py). nano (production denominator) is
# timed in three processes, one before and two after the PyTorch variants, on the same GPU:
# the GPU switches between performance states, so one process can land in either.
#   sbatch had_test/run_bench.sh
set -euo pipefail
module load miniconda3/26.1.1
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate mamba3
export PATH="$CONDA_PREFIX/bin:$PATH"
export HF_HOME=/home/m314510193/GithubMamba3Train/hf_cache
export HF_HUB_OFFLINE=1
NANO=/home/m314510193/GithubMamba3Train/RTX6000_mamba3     # `nano` branch: fused kernels
TORCH=/home/m314510193/GithubMamba3Train/RTX6000_had_test   # `had_test_rtx6000`: PyTorch MIMO
HERE=$TORCH/had_test
# nano's decode step needs apache-tvm-ffi >= 0.1.10 (env: 0.1.9); see run_check.sh.
TVMFFI=$HERE/_build/tvm_ffi_0.1.10
cd "$HERE"
nvidia-smi --query-gpu=name,driver_version,clocks.max.sm --format=csv,noheader
echo "node: $SLURMD_NODENAME"
echo "nano branch: $(git -C $NANO rev-parse --abbrev-ref HEAD) $(git -C $NANO rev-parse --short HEAD)"
echo "torch branch: $(git -C $TORCH rev-parse --abbrev-ref HEAD) $(git -C $TORCH rev-parse --short HEAD)"
PYTHONPATH="$TVMFFI:$NANO:$HERE" python bench.py --impl nano --tag "${SLURM_JOB_ID}_a"
PYTHONPATH="$TORCH:$HERE" python bench.py --impl torch --tag "${SLURM_JOB_ID}"
PYTHONPATH="$TVMFFI:$NANO:$HERE" python bench.py --impl nano --tag "${SLURM_JOB_ID}_b"
PYTHONPATH="$TVMFFI:$NANO:$HERE" python bench.py --impl nano --tag "${SLURM_JOB_ID}_c"
