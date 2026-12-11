"""Metrics of the retrained ForcingNet with saved weights (forcingnet_v8c.py -> <out>/forcingnet_v8c_weights). NEW files only:
 - retrain_metrics.csv: per glacier x seed: val RMSE of G (SW down), LWin, RH2, U2 (from the summary json), best epoch, epochs, GPU seconds,
   weight file and its md5;
 - check_vs_delivered.csv: max |difference| of the monthly table and of the summary numbers vs the delivered runs (forcingnet/ = report run,
   forcingnet_hist/ + forcingnet_hist_s15/ = curves runs)."""
import glob
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p2paths import OUT  # noqa: E402

O = Path(OUT)
F = O / "forcingnet_v8c_weights"
rows, chk = [], []
for f in sorted(glob.glob(str(F / "*_seed*_summary.json"))):
    j = json.loads(Path(f).read_text())
    c, s = j["code"], int(j["seed"])
    w = F / "weights" / f"{c}_seed{s}.pt"
    rows.append(dict(code=c, seed=s, best_epoch=j["best_epoch"], epochs_run=j["epochs_run"], val_loss=j["val_loss"],
                     **{f"val_RMSE_{k}": v for k, v in j["val_RMSE"].items()}, gpu_seconds=j["seconds"], device=j.get("device"),
                     weights=str(w.relative_to(O)) if w.exists() else "MISSING", weights_md5=hashlib.md5(w.read_bytes()).hexdigest() if w.exists() else ""))
    for ref in ("forcingnet", "forcingnet_hist" if s <= 20261214 else "forcingnet_hist_s15"):
        a, b = O / ref / f"{c}_seed{s}_monthly.csv", F / f"{c}_seed{s}_monthly.csv"
        if a.exists() and b.exists():
            A, B = pd.read_csv(a), pd.read_csv(b)
            num = A.select_dtypes("number").columns
            chk.append(dict(code=c, seed=s, reference=ref, file="monthly", max_abs_diff=float(np.nanmax(np.abs(A[num].to_numpy(float) - B[num].to_numpy(float))))))
        ja = O / ref / f"{c}_seed{s}_summary.json"
        if ja.exists():
            ra = json.loads(ja.read_text())
            pair = [(ra["val_loss"], j["val_loss"]), (ra["best_epoch"], j["best_epoch"])] + [(ra["val_RMSE"][k], j["val_RMSE"][k]) for k in j["val_RMSE"]]
            d = [abs(x - y) for x, y in pair if x is not None and y is not None] + [0.0 if (x is None and y is None) else np.inf for x, y in pair if (x is None) != (y is None)]
            chk.append(dict(code=c, seed=s, reference=ref, file="summary (val loss, best epoch, val RMSE)", max_abs_diff=float(max(d))))
R = pd.DataFrame(rows)
R.to_csv(F / "retrain_metrics.csv", index=False)
C = pd.DataFrame(chk)
C.to_csv(F / "check_vs_delivered.csv", index=False)
pd.set_option("display.width", 250)
print(R.groupby("code")[[c for c in R.columns if c.startswith("val_RMSE")] + ["best_epoch"]].agg(["mean", "std"]).round(3).to_string())
print(C.groupby(["reference", "file"]).max_abs_diff.max().to_string())
print("weights:", int((R.weights != "MISSING").sum()), "of", len(R))
