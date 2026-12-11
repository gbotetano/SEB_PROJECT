#!/bin/bash
# SEB_PROJECT: ML with diversity (leave one glacier out), one GPU process.
# Usage: sbatch slurm/gpu_mlmulti.sbatch [seeds] [max_epochs]
#SBATCH -p gpu
#SBATCH --qos=gpu
#SBATCH --gres=gpu:1
#SBATCH --job-name=p2_mlmulti
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --no-requeue
#SBATCH --output=${gia_root}/model_v8_dev/m2/seb/logs/%x_%j.out
module load miniconda3/24.1.2; source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate teacher
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONWARNINGS=ignore
cd ${gia_root}/model_v8
echo "git $(git rev-parse --short HEAD) branch $(git rev-parse --abbrev-ref HEAD); $(date)"
nvidia-smi --query-gpu=index,name,memory.total --format=csv
python -u src/ml_multi.py "$@"   # env ML_OUT selects the output dir
echo "done $(date)"
