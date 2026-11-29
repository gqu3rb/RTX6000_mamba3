#!/bin/bash
#SBATCH --account=MST115278
#SBATCH --job-name=wq_diag
#SBATCH --partition=8gpus
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --output=/home/m314510193/GithubMamba3Train/RTX6000_had_test/had_test/logs/wq_diag_%j.log
# Single-row diagnostics for wq_sweep on both implementations (see wq_diag.py).
set -euo pipefail
module load miniconda3/26.1.1
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate mamba3
export PATH="$CONDA_PREFIX/bin:$PATH"
export HF_HOME=/home/m314510193/GithubMamba3Train/hf_cache
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
NANO=/home/m314510193/GithubMamba3Train/RTX6000_mamba3
TORCH=/home/m314510193/GithubMamba3Train/RTX6000_had_test
HERE=$TORCH/had_test
cd "$HERE"
PYTHONPATH="$NANO:$HERE" python wq_diag.py nano
PYTHONPATH="$TORCH:$HERE" python wq_diag.py torch
