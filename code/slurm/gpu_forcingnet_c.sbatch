#!/bin/bash
# SEB_PROJECT, question C: ForcingNet under warming, one GPU process, glaciers in priority order (5 with albedo first, then QIC), 10 seeds each.
# Usage: sbatch slurm/gpu_forcingnet.sbatch [CODE ...]
#SBATCH -p gpu
#SBATCH --qos=gpu
#SBATCH --gres=gpu:1
#SBATCH --job-name=p2_fnetc
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=00:40:00
#SBATCH --no-requeue
#SBATCH --output=${gia_root}/model_v8_dev/m2/seb/logs/%x_%j.out
module load miniconda3/24.1.2; source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate teacher
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONWARNINGS=ignore
cd ${gia_root}/model_v8
echo "git $(git rev-parse --short HEAD) branch $(git rev-parse --abbrev-ref HEAD); $(date)"
nvidia-smi --query-gpu=index,name,memory.total --format=csv
for c in ${@:-ZON AG SG QQG ANT QIC}; do python -u src/forcingnet_v8b.py $c 20261215,20261216,20261217,20261218,20261219 || echo "FAIL $c"; done
echo "done $(date)"
