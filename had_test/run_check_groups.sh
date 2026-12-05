#!/bin/bash
#SBATCH --account=MST115278
#SBATCH --job-name=had_check_groups
#SBATCH --partition=8gpus
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --gres=gpu:1
#SBATCH --time=00:30:00
#SBATCH --output=/home/m314510193/GithubMamba3Train/RTX6000_had_test/had_test/logs/check_groups_%j.log
# Each transform group turned off on its own keeps the model equivalent to noh (check_groups.py).
#   sbatch had_test/run_check_groups.sh
set -euo pipefail
module load miniconda3/26.1.1
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate mamba3
export PATH="$CONDA_PREFIX/bin:$PATH"
export HF_HOME=/home/m314510193/GithubMamba3Train/hf_cache
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
TORCH=/home/m314510193/GithubMamba3Train/RTX6000_had_test
HERE=$TORCH/had_test
cd "$HERE"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
PYTHONPATH="$TORCH:$HERE" python check_groups.py
