"""Summary of the retrained ML1 multi-glacier (ml_multi_test.py -> <out>/ml_multi_e200_test). Writes NEW files only, in that folder:
 - check_vs_ml_multi_e200.csv: max |difference| of every shared column vs the delivered run (ml_multi_e200), per column;
 - ratio_plus2.csv: the +2 K ratio as in the scorecard (fig 9): per member dS = median over seeds of dSMB_ml, dT = harmonized teacher dSMB;
   per glacier the median over members of dS/dT; reported as the median over the 7 glaciers (the 0.13 of the report) and the equal-glacier mean;
   for the new and the delivered run;
 - test_summary.csv: r_test_daily and RMSE_test_annual_rate (and RMSE_test_daily, bias) as the equal-glacier summary per seed (mean over glaciers of
   the mean over the held-out members), then mean and sd over the 10 seeds; also the P3 convention (member mean over seeds -> glacier-equal mean) and,
   for comparison, ML1 / ML2 P0b computed the same way from their delivered rows."""
import glob
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p2paths import OUT  # noqa: E402

O = Path(OUT)
N = O / "ml_multi_e200_test"
new = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(N / "fold_*_seed*.csv")))], ignore_index=True)
old = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(O / "ml_multi_e200" / "fold_*_seed*.csv")))], ignore_index=True)
k = ["heldout", "member", "seed"]
m = old.merge(new, on=k, suffixes=("_old", "_new"))
chk = []
for c in [c for c in old.columns if c not in k and c != "sec"]:
    chk.append(dict(column=c, n=len(m), max_abs_diff=float(np.nanmax(np.abs(m[c + "_old"] - m[c + "_new"]))), rows_old=len(old), rows_new=len(new)))
pd.DataFrame(chk).to_csv(N / "check_vs_ml_multi_e200.csv", index=False)
H = pd.read_csv(O / "harmonized" / "teacher_dSMB_harmonized.csv").set_index(["code", "member"]).dSMB_teacher_harmonized
rr = []
for lab, R in (("retrained (ml_multi_e200_test)", new), ("delivered (ml_multi_e200)", old)):
    M = R.groupby(["heldout", "member"]).dSMB_ml.median().reset_index()
    M["dT"] = [H.loc[(c, int(mm))] for c, mm in zip(M.heldout, M.member)]
    g = M.groupby("heldout").apply(lambda d: np.median(d.dSMB_ml / d.dT))
    rr.append(dict(run=lab, ratio_median_over_glaciers=float(g.median()), ratio_equal_glacier_mean=float(g.mean()),
                   **{f"ratio_{c}": float(v) for c, v in g.items()}))
pd.DataFrame(rr).to_csv(N / "ratio_plus2.csv", index=False)
T = ["r_test_daily", "RMSE_test_annual_rate", "RMSE_test_daily", "bias_test_annual_rate"]
out = []


def summ(R, name, code_col):
    ps = R.groupby(["seed", code_col])[T].mean().groupby("seed").mean()
    pm = R.groupby([code_col, "member"])[T].mean().groupby(code_col).mean().mean()
    d = dict(model=name, n_seeds=len(ps), n_glaciers=R[code_col].nunique(), n_members=R.groupby([code_col, "member"]).ngroups)
    for t in T:
        d[f"{t}_equal_glacier_mean_over_seeds"] = float(ps[t].mean())
        d[f"{t}_sd_over_seeds"] = float(ps[t].std(ddof=1))
        d[f"{t}_P3_convention"] = float(pm[t])
    out.append(d)


summ(new, "ML1 multi-glacier (leave glacier out), retrained, held-out glacier", "heldout")
p0b = pd.concat([pd.read_csv(f) for f in glob.glob(str(O / "ml_student_stop15n" / "rows" / "*.csv"))])
for net in ("ML1", "ML2"):
    summ(p0b[p0b.model == net], f"{net} P0b (default, 10 seeds x 84 members; delivered rows)", "code")
S = pd.DataFrame(out)
S.to_csv(N / "test_summary.csv", index=False)
pd.set_option("display.width", 250)
print(pd.DataFrame(chk).to_string(index=False))
print(pd.DataFrame(rr).round(4).to_string(index=False))
print(S.round(4).T.to_string())
