#!/bin/bash
# SEB_PROJECT: one shell command line on CPU with the environment of cpu_py.sbatch (frozen code env, OMP_NUM_THREADS = cores). Usage:
# sbatch [-c N --mem M -t T -w NODE] slurm/cpu_cmd.sbatch "<VAR=... python -u script.py args>"   (submit from the repo root)
#SBATCH -p normal
#SBATCH --job-name=p2_cmd
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=${gia_root}/model_v8_dev/m2/seb/logs/%x_%j.out
module load miniconda3/24.1.2; source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate teacher
export CODE=${gia_root}/model_v8_dev/m2/diag/code_fcf185c_ro
source "$SLURM_SUBMIT_DIR/slurm/m2_env.sh"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
cd "$SLURM_SUBMIT_DIR"
echo "git $(git rev-parse --short HEAD) branch $(git rev-parse --abbrev-ref HEAD) on $(hostname) $(date)"
bash -c "$1" 2>&1 | grep --line-buffered -v -i "warn\|oneMKL"
exit ${PIPESTATUS[0]}
