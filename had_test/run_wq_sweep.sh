#!/bin/bash
#SBATCH --account=MST115278
#SBATCH --job-name=wq_sweep
#SBATCH --partition=8gpus
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --output=/home/m314510193/GithubMamba3Train/RTX6000_had_test/had_test/logs/wq_sweep_%j.log
# Cumulative weight-quantization sweep (see wq_sweep.py), on nano's fused BF16 kernels.
#   sbatch --export=ALL,METHOD=rtn,RULE=base had_test/run_wq_sweep.sh
#   METHOD = rtn | gptq,  RULE = base | step,  N_DOCS (default 5153)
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
echo "method=$METHOD rule=$RULE criterion=${CRITERION:-lambada}"
PYTHONPATH="$NANO:$HERE" python wq_sweep.py --method "$METHOD" --rule "$RULE" \
    --criterion "${CRITERION:-lambada}" --n_docs "${N_DOCS:-5153}"
