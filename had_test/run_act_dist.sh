#!/bin/bash
#SBATCH --account=MST115278
#SBATCH --job-name=act_dist
#SBATCH --partition=8gpus
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --gres=gpu:1
#SBATCH --time=08:00:00
#SBATCH --output=/home/m314510193/GithubMamba3Train/RTX6000_had_test/had_test/logs/act_dist_%j.log
# Activation distribution with GPTQ weights (act_dist.py). Results in had_test/logs/act_dist/.
#   sbatch --export=ALL,VARIANT=had had_test/run_act_dist.sh               # noh | fused | had
#   sbatch --export=ALL,VARIANT=had,OFF=ssm had_test/run_act_dist.sh       # had minus one group
#   sbatch --array=0-15 --export=ALL,VARIANT=had had_test/run_act_dist.sh  # had minus each group
#   nano check (BF16 weights, same windows), then act_metrics.py --compare:
#   sbatch --export=ALL,IMPL=nano,WEIGHTS=bf16,N_SEQ=256 had_test/run_act_dist.sh
#   sbatch --export=ALL,VARIANT=noh,WEIGHTS=bf16,N_SEQ=256 had_test/run_act_dist.sh
set -euo pipefail
module load miniconda3/26.1.1
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate mamba3
export PATH="$CONDA_PREFIX/bin:$PATH"
export HF_HOME=/home/m314510193/GithubMamba3Train/hf_cache
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
TORCH=/home/m314510193/GithubMamba3Train/RTX6000_had_test   # `had_test_rtx6000`: PyTorch MIMO
NANO=/home/m314510193/GithubMamba3Train/RTX6000_mamba3      # `nano`: fused kernels
HERE=$TORCH/had_test
# had_quant.GROUPS, in order; the array index picks the group to turn off
HAD_GROUPS=(Q x z B_raw C_raw ADT C_normed BC_rope ssm z_post_silu y_mimo_ver_ew_mult y_pre_outproj
            mlp_up mlp_gate mlp_silu mlp_act)
if [ -n "${SLURM_ARRAY_TASK_ID:-}" ]; then OFF=${HAD_GROUPS[$SLURM_ARRAY_TASK_ID]}; fi
IMPL=${IMPL:-torch}
ROOT=$TORCH; if [ "$IMPL" = nano ]; then ROOT=$NANO; fi
cd "$HERE"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
echo "branch: $(git -C $ROOT rev-parse --abbrev-ref HEAD) $(git -C $ROOT rev-parse --short HEAD)"
echo "impl=$IMPL variant=${VARIANT:-had} off=${OFF:-} weights=${WEIGHTS:-gptq} n_seq=${N_SEQ:-4096}"
PYTHONPATH="$ROOT:$HERE" python act_dist.py --impl "$IMPL" --variant "${VARIANT:-had}" \
    --off "${OFF:-}" --weights "${WEIGHTS:-gptq}" --n_seq "${N_SEQ:-4096}" --batch "${BATCH:-16}" \
    --state_every "${STATE_EVERY:-8}"
