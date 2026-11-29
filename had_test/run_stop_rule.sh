#!/bin/bash
#SBATCH --account=MST115278
#SBATCH --job-name=had_stop_rule
#SBATCH --partition=8gpus
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --output=/home/m314510193/GithubMamba3Train/RTX6000_had_test/had_test/logs/stop_rule_%j.log
# Stopping rule of the Model B training for one checkpoint (stop_rule.py).
#   sbatch had_test/run_stop_rule.sh                      # once: the open weights as the 100B point
#   sbatch --export=ALL,CKPT=/home/m314510193/GithubMamba3Train/mamba3_training/checkpoints/mamba3_187m_B/tokens-2B.ckpt \
#          had_test/run_stop_rule.sh
# The checkpoint is first exported with mamba3_training/export_hf.py (nano tree), then evaluated
# with the PyTorch MIMO tree; the two trees cannot be imported in one process.
# Results: had_test/logs/stop_rule_<run>.json (one entry per checkpoint), verdict at the end of the log.
set -euo pipefail
module load miniconda3/26.1.1
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate mamba3
export PATH="$CONDA_PREFIX/bin:$PATH"
export HF_HOME=/home/m314510193/GithubMamba3Train/hf_cache
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
TRAIN=/home/m314510193/GithubMamba3Train/mamba3_training
NANO=/home/m314510193/GithubMamba3Train/RTX6000_mamba3     # `nano` branch: the training code's model
TORCH=/home/m314510193/GithubMamba3Train/RTX6000_had_test   # `had_test_rtx6000`: PyTorch MIMO
HERE=$TORCH/had_test
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
if [ -z "${CKPT:-}" ]; then
    cd "$HERE"
    PYTHONPATH="$TORCH:$HERE" python stop_rule.py --reference
    exit 0
fi
CKPT=$(readlink -f "$CKPT")
RUN=$(basename "$(dirname "$CKPT")")          # e.g. mamba3_187m_B
NAME=$(basename "$CKPT" .ckpt)                # e.g. tokens-2B
N=${NAME#tokens-}; N=${N%B}                   # e.g. 2
OUT=$TRAIN/hf_export/$RUN/$NAME
if [ ! -f "$OUT/pytorch_model.bin" ]; then
    (cd "$TRAIN" && PYTHONPATH="$NANO" python export_hf.py "$CKPT" --out "$OUT")
fi
cd "$HERE"
PYTHONPATH="$TORCH:$HERE" python stop_rule.py --model "$OUT" --tokens "$N" --state "logs/stop_rule_${RUN}.json"
