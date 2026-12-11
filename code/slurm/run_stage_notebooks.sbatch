#!/bin/bash
# SEB_PROJECT: executes the 10 stage notebooks (notebooks/seb/01..10) with jupyter nbconvert, in place (saved with their outputs). RECOMPUTE=False
# (check mode) unless given: sbatch slurm/run_stage_notebooks.sbatch [-p RECOMPUTE True] (submit from the repository root).
#SBATCH -p normal
#SBATCH --job-name=p2_nbs
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=${gia_root}/model_v8_dev/m2/seb/logs/%x_%j.out
module load miniconda3/24.1.2; source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate teacher
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK PYTHONWARNINGS=ignore
cd "$SLURM_SUBMIT_DIR"
echo "git $(git rev-parse --short HEAD) on $(hostname) $(date)"
rc=0
for nb in notebooks/seb/[0-9][0-9]_*.ipynb; do
  t0=$(date +%s)
  jupyter nbconvert --to notebook --execute --inplace "$nb" > /dev/null 2>&1; r=$?
  echo "$(basename $nb) exit $r $(( $(date +%s) - t0 )) s"; [ $r -ne 0 ] && rc=$r
done
exit $rc
