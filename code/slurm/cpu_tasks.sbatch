#!/bin/bash
# SEB_PROJECT: one whole node of the normal partition running a list of 1-core shell commands (one per line), 64 at a time.
# Usage: sbatch slurm/cpu_tasks.sbatch <file with commands>
#SBATCH -p normal
#SBATCH --job-name=p2_tasks
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=200G
#SBATCH --time=03:00:00
#SBATCH --output=${gia_root}/model_v8_dev/m2/seb/logs/%x_%j.out
module load miniconda3/24.1.2; source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate teacher
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONWARNINGS=ignore
cd ${gia_root}/model_v8
echo "git $(git rev-parse --short HEAD) on $(hostname) at $(date); $(wc -l < $1) tasks"
cat "$1" | xargs -P 64 -I{} bash -c '{} > /dev/null 2>&1 && echo "OK {} $(date +%H:%M)" || echo "FAIL {} $(date +%H:%M)"'
echo "done $(date)"
