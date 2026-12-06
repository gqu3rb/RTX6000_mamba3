#!/bin/bash
#SBATCH --account=MST115278
#SBATCH --job-name=wq_scale
#SBATCH --partition=8gpus
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --output=/home/m314510193/GithubMamba3Train/RTX6000_had_test/had_test/logs/wq_scale_%j.log
# The 187M kept weight spec on another Mamba-3 MIMO size (see wq_scale.py), on nano's fused BF16 kernels.
#   sbatch --export=ALL,MODEL=/work/m314510193/hf_models/mamba3-mimo-444m had_test/run_wq_scale.sh
set -euo pipefail
module load miniconda3/26.1.1
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate mamba3
export PATH="$CONDA_PREFIX/bin:$PATH"
export HF_HOME=/home/m314510193/GithubMamba3Train/hf_cache
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
NANO=/home/m314510193/GithubMamba3Train/RTX6000_mamba3     # `nano` branch: fused kernels
HERE=/home/m314510193/GithubMamba3Train/RTX6000_had_test/had_test
cd "$HERE"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
echo "nano branch: $(git -C $NANO rev-parse --abbrev-ref HEAD) $(git -C $NANO rev-parse --short HEAD)"
echo "model=$MODEL"
PYTHONPATH="$NANO:$HERE" python wq_scale.py --model "$MODEL"
