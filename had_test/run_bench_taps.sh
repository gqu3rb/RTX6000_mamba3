#!/bin/bash
#SBATCH --account=MST115278
#SBATCH --job-name=had_taps
#SBATCH --partition=8gpus
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --gres=gpu:1
#SBATCH --time=01:30:00
#SBATCH --output=/home/m314510193/GithubMamba3Train/RTX6000_had_test/had_test/logs/bench_taps_%j.log
# Cost of each tap's online transforms and INT8 quantizer inside `had` (see bench_taps.py).
#   sbatch had_test/run_bench_taps.sh
set -euo pipefail
module load miniconda3/26.1.1
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate mamba3
export PATH="$CONDA_PREFIX/bin:$PATH"
export HF_HOME=/home/m314510193/GithubMamba3Train/hf_cache
export HF_HUB_OFFLINE=1
TORCH=/home/m314510193/GithubMamba3Train/RTX6000_had_test   # `had_test_rtx6000`: PyTorch MIMO
HERE=$TORCH/had_test
cd "$HERE"
nvidia-smi --query-gpu=name,driver_version,clocks.max.sm --format=csv,noheader
echo "node: $SLURMD_NODENAME"
echo "torch branch: $(git -C $TORCH rev-parse --abbrev-ref HEAD) $(git -C $TORCH rev-parse --short HEAD)"
PYTHONPATH="$TORCH:$HERE" python bench_taps.py "$@"
