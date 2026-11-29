#!/bin/bash
#SBATCH --account=MST115278
#SBATCH --job-name=had_check
#SBATCH --partition=8gpus
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --gres=gpu:1
#SBATCH --time=03:00:00
#SBATCH --output=/home/m314510193/GithubMamba3Train/RTX6000_had_test/had_test/logs/check_%j.log
# Correctness checks of the had_test experiment (see check.py). The `dev` partition now
# requires >= 16 GPUs per job (QOS p_dev), so this uses `8gpus` (1-8 GPUs, same H200 nodes).
#   sbatch had_test/run_check.sh            # full LAMBADA (5153 docs)
#   sbatch --export=ALL,N_DOCS=200 had_test/run_check.sh
set -euo pipefail
module load miniconda3/26.1.1
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate mamba3
export PATH="$CONDA_PREFIX/bin:$PATH"
export HF_HOME=/home/m314510193/GithubMamba3Train/hf_cache
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
NANO=/home/m314510193/GithubMamba3Train/RTX6000_mamba3     # `nano` branch: fused kernels
TORCH=/home/m314510193/GithubMamba3Train/RTX6000_had_test   # `had_test_rtx6000`: PyTorch MIMO
HERE=$TORCH/had_test
# nano needs two apache-tvm-ffi versions, which cannot share one process:
#   prefill (TileLang 0.1.8): works with the env's 0.1.9, fails to compile with 0.1.10
#     ('_NestedLoopCheckVisitor' object has no attribute '_inst');
#   decode (CuTe DSL, nvidia-cutlass-dsl 4.6.0): calls make_kwargs_wrapper(map_dataclass_to_tuple=...),
#     which needs >= 0.1.10.
# 0.1.10 is installed under _build/ (pip --target) and put first on PYTHONPATH for decode only.
TVMFFI=$HERE/_build/tvm_ffi_0.1.10
N_DOCS="${N_DOCS:-5153}"
cd "$HERE"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
echo "nano branch: $(git -C $NANO rev-parse --abbrev-ref HEAD) $(git -C $NANO rev-parse --short HEAD)"
echo "torch branch: $(git -C $TORCH rev-parse --abbrev-ref HEAD) $(git -C $TORCH rev-parse --short HEAD)"
[ "${SKIP_NANO:-0}" = 1 ] || PYTHONPATH="$NANO:$HERE" python check.py --impl nano --n_docs "$N_DOCS"
[ "${SKIP_NANO:-0}" = 1 ] || PYTHONPATH="$TVMFFI:$NANO:$HERE" python check.py --impl nano_decode --n_docs "$N_DOCS"
PYTHONPATH="$TORCH:$HERE" python check.py --impl torch --n_docs "$N_DOCS"
