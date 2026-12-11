"""LUPI criteria (written beforehand in REPORTE_SEB.md), decided with L2; L1 and L2_annual reported the same way.
(a) relative dSMB error < 20 % in >= 5 of 7 glaciers, members inside the bounds only; (b) within-glacier Spearman >= 0.6 in >= 3 of SG, AG,
ANT, QIC (90 % bootstrap CI, 5000 resamples, seed 20261210); (c) median val RMSE of the annual MB not worse than the best of DD / PDD
(COSIPY teacher, prueba 0); LUPI: median Spearman over SG, AG, ANT, QIC >= 0.50 (= +0.3 over the annual-only principal student, 0.20).
Writes lupi/lupi_spearman.csv and lupi/lupi_criteria.csv."""
from p2paths import GIA, V8DIR, REPO  # noqa: F401  (configs/paths.yaml)
import sys as _sys
_sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from p2config import seeds as _seeds  # noqa: E402  (configs/seeds.yaml)
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

O = Path(GIA + "/model_v8_dev/m2/seb")
L = pd.read_csv(O / "lupi" / "lupi_members.csv")
T = pd.read_csv(O / "p0" / "ti_teacher_dSMB.csv")
T = T[T.teacher == "COSIPY"]
DEC = ["SG", "AG", "ANT", "QIC"]
BASE_MEDIAN = 0.20          # principal student (annual only), median of SG 0.19, AG 0.20, ANT 0.46, QIC 0.12 (student_spearman.csv)


def spear(x, y):
    return np.nan if (np.unique(x).size < 2 or np.unique(y).size < 2) else spearmanr(x, y).correlation


rng = np.random.default_rng(_seeds()["bootstrap"])
sp = []
for (fit, c), g in L.groupby(["fit", "code"]):
    x, y = g.dSMB_student.values, g.dSMB_teacher.values
    r = spear(x, y)
    bs = [spear(x[i], y[i]) for i in (rng.integers(0, len(g), len(g)) for _ in range(5000))] if np.isfinite(r) and len(g) >= 3 else []
    lo, hi = np.nanpercentile(bs, [5, 95]) if bs else (np.nan, np.nan)
    sp.append(dict(fit=fit, code=c, n_members=len(g), spearman_r=r, ci90_lo=lo, ci90_hi=hi, decides=c in DEC))
SP = pd.DataFrame(sp)
SP.to_csv(O / "lupi" / "lupi_spearman.csv", index=False)
best_c = min(T.groupby("code").DD_RMSE_val.median().dropna().median(), T.groupby("code").PDD_RMSE_val.median().dropna().median())
rows = []
for fit, g in L.groupby("fit"):
    g = g.copy()
    per_in = g.groupby("code").apply(lambda x: x.relerr[~x.edge.astype(bool)].median() if (~x.edge.astype(bool)).any() else np.nan)
    s = SP[(SP.fit == fit) & SP.decides]
    rv = g.groupby("code").RMSE_annual_val.median().dropna()
    med = float(s.spearman_r.median())
    rows.append(dict(fit=fit, n_members=len(g), pct_edge=100 * g.edge.astype(bool).mean(), relerr_median_over_glaciers=float(g.groupby("code").relerr.median().median()),
                     a_glaciers=int((per_in < 0.2).sum()), a_list=" ".join(per_in.index[per_in < 0.2]), verdict_a="PASS" if (per_in < 0.2).sum() >= 5 else "FAIL",
                     b_glaciers=int((s.spearman_r >= 0.6).sum()), b_r=" ".join(f"{c}:{r:.2f}" for c, r in zip(s.code, s.spearman_r)),
                     verdict_b="PASS" if (s.spearman_r >= 0.6).sum() >= 3 else "FAIL",
                     c_RMSE_val_median=float(rv.median()), c_best_DD_PDD=best_c, verdict_c="PASS" if rv.median() <= best_c + 1e-12 else "FAIL",
                     spearman_median_4=med, lupi_gain_vs_annual_student=med - BASE_MEDIAN, verdict_lupi="PASS" if med >= 0.50 else "FAIL",
                     RMSE_albedo_daily_val_median=float(g.groupby("code").RMSE_albedo_daily_val.median().dropna().median())))
R = pd.DataFrame(rows)
R.to_csv(O / "lupi" / "lupi_criteria.csv", index=False)
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 40)
print(SP.round(2).to_string(index=False))
print(R.round(3).to_string(index=False))
