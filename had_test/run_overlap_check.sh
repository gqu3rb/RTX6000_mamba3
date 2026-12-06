#!/bin/bash
#SBATCH --account=MST115278
#SBATCH --job-name=overlap_check
#SBATCH --partition=8gpus
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --output=/home/m314510193/GithubMamba3Train/RTX6000_had_test/had_test/logs/overlap_check_%j.log
# Is the weight sweep's held-out FineWeb perplexity optimistic? (overlap_check.py)
#   sbatch had_test/run_overlap_check.sh
set -euo pipefail
module load miniconda3/26.1.1
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate mamba3
export PATH="$CONDA_PREFIX/bin:$PATH"
export HF_HOME=/home/m314510193/GithubMamba3Train/hf_cache
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
TORCH=/home/m314510193/GithubMamba3Train/RTX6000_had_test   # `had_test_rtx6000`: PyTorch MIMO
HERE=$TORCH/had_test
cd "$HERE"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
echo "torch branch: $(git -C $TORCH rev-parse --abbrev-ref HEAD) $(git -C $TORCH rev-parse --short HEAD)"
PYTHONPATH="$TORCH:$HERE" python overlap_check.py
