#!/bin/bash
# SEB_PROJECT: a list of shell command lines run ONE AFTER ANOTHER on one GPU (one process on the GPU at a time). Usage (from the repo root):
# sbatch [-t T -w NODE] slurm/gpu_cmds.sbatch <file with one command per line>
#SBATCH -p gpu
#SBATCH --qos=gpu
#SBATCH --gres=gpu:1
#SBATCH --job-name=p2_gcmd
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=${gia_root}/model_v8_dev/m2/seb/logs/%x_%j.out
module load miniconda3/24.1.2; source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate teacher
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONWARNINGS=ignore
cd "$SLURM_SUBMIT_DIR"
echo "git $(git rev-parse --short HEAD) branch $(git rev-parse --abbrev-ref HEAD) on $(hostname) $(date)"
nvidia-smi --query-gpu=index,name,memory.total --format=csv
while IFS= read -r cmd; do [ -z "$cmd" ] && continue; bash -c "$cmd" > /dev/null 2>&1 && echo "OK $cmd $(date +%H:%M:%S)" || echo "FAIL $cmd $(date +%H:%M:%S)"; done < "$1"
echo "done $(date)"
