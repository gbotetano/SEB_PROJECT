#!/bin/bash
# DASC P6: random search (configs/dasc_hpo.yaml), one GPU process, trials sequential; 1 seed per trial, the 7 selected members.
#SBATCH -p gpu
#SBATCH --qos=gpu
#SBATCH --gres=gpu:1
#SBATCH --job-name=p2_hpo
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --output=${gia_root}/model_v8_dev/m2/seb/logs/%x_%j.out
module load miniconda3/24.1.2; source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate teacher
export PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore CUBLAS_WORKSPACE_CONFIG=:4096:8
cd ${gia_root}/model_v8
python - <<'PY'
import yaml, subprocess, os, time
c = yaml.safe_load(open("configs/dasc_hpo.yaml"))
P = "${gia_root}/model_v8_dev/m2/seb/dasc_hpo"
for net in ("ML1", "ML2"):
    for tr in c["trials"][net]:
        for code, m in c["members"].items():
            env = dict(os.environ, ML_DEVICE="cuda", ML_STOP="train15n", ML_SEEDS="20261210", ML_OUT=f"{P}/{net}_t{tr['trial']:02d}",
                       ML_HIDDEN=str(tr["hidden"]), ML_LAYERS=str(tr["layers"]), ML_LR=str(tr["lr"]), ML_DROPOUT=str(tr["dropout"]), ML_WD=str(tr["weight_decay"]),
                       ML_SEQ=str(tr.get("seq", 365)))
            t0 = time.time()
            r = subprocess.run(["python", "-u", "src/ml_student_v3.py", code, str(m), net, "main", "300"], env=env, capture_output=True, text=True)
            print(net, tr["trial"], code, "OK" if r.returncode == 0 else "FAIL " + r.stderr[-300:], f"{time.time() - t0:.0f} s", flush=True)
PY
