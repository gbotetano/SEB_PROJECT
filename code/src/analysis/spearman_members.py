"""Within-glacier Spearman between dSMB_student and dSMB_teacher over the teacher's members (Gianella 10-dic; for prueba 0 a metric added
after seeing the result). Glaciers that decide: SG, AG, ANT, QIC (COSIPY members 28, 18, 12, 11); 90 % percentile bootstrap CI (5000
resamples of members, seed 20261210); undefined (NaN) when the student gives the same value to every member.
Usage: python spearman_members.py   -> p0/p0_spearman.csv and, if the student was run, student/student_spearman.csv"""
from p2paths import GIA, V8DIR, REPO  # noqa: F401  (configs/paths.yaml)
import sys as _sys
_sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from p2config import seeds as _seeds  # noqa: E402  (configs/seeds.yaml)
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

O = Path(GIA + "/model_v8_dev/m2/seb")
DEC = ["SG", "AG", "ANT", "QIC"]


def spear(x, y):
    if np.unique(x).size < 2 or np.unique(y).size < 2:
        return np.nan
    return spearmanr(x, y).correlation


def run(df, students, groupcols):
    rng = np.random.default_rng(_seeds()["bootstrap"])
    rows = []
    for keys, g in df.groupby(groupcols):
        keys = keys if isinstance(keys, tuple) else (keys,)
        kd = dict(zip(groupcols, keys))
        if len(g) < 3:
            continue
        for s in students:
            x, y = g[s].values, g.dSMB_teacher.values
            r = spear(x, y)
            bs = []
            if np.isfinite(r):
                for _ in range(5000):
                    i = rng.integers(0, len(g), len(g))
                    bs.append(spear(x[i], y[i]))
            lo, hi = (np.nanpercentile(bs, [5, 95]) if bs else (np.nan, np.nan))
            rows.append(dict(**kd, student=s, n_members=len(g), spearman_r=r, ci90_lo=lo, ci90_hi=hi, n_unique_student=int(np.unique(x).size),
                             decides=kd.get("code") in DEC and kd.get("teacher") == "COSIPY", pass_0p6=bool(np.isfinite(r) and r >= 0.6)))
    return pd.DataFrame(rows)


T = pd.read_csv(O / "p0" / "ti_teacher_dSMB.csv")
P0 = run(T, ["dSMB_DD", "dSMB_PDD", "dSMB_DD_free"], ["code", "teacher"])
P0.to_csv(O / "p0" / "p0_spearman.csv", index=False)
pd.set_option("display.width", 220)
print(P0[P0.decides].round(2).to_string(index=False))
f = O / "student" / "student_oerlemans_dSMB.csv"
if f.exists():
    St = pd.read_csv(f)
    SS = run(St, ["dSMB_student"], ["variant", "code", "teacher"])
    SS.to_csv(O / "student" / "student_spearman.csv", index=False)
    print(SS[SS.decides].round(2).to_string(index=False))
