"""Seed rule for the structured students (Gianella 10-dic; written beforehand in REPORTE_SEB.md): 10 starts = 10 LHS seeds
(20261210 = the first run; 20261211-19 in multistart/s<seed>/). Per family and member, best fit of k starts = the start with the lowest
calibration loss on train (RMSE_train for the annual student, J for LUPI and the teacher-phase fits). For each single seed, best-of-5 and
best-of-10: criteria (a) relerr < 20 % in >= 5 of 7 glaciers (members inside the bounds, median per glacier), (b) Spearman >= 0.6 in >= 3 of
SG, AG, ANT, QIC (COSIPY), (c) median val RMSE not worse than the best of DD / PDD (student/student_criteria.csv, per teacher), and the
LUPI / phase rule (median Spearman over SG, AG, ANT, QIC >= 0.50); mechanism c1 (relerr down and train RMSE up, c1phys vs c1 free, same k).
Also: fraction of members whose chosen start changes between best-of-5 and best-of-10, and the median |change| of their dSMB(+2 K).
Writes multistart/multistart_criteria.csv, multistart_bestfit_change.csv, multistart_members_best.csv."""
from p2paths import GIA, V8DIR, REPO  # noqa: F401  (configs/paths.yaml)
import sys as _sys
_sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from p2config import seeds as _seeds  # noqa: E402  (configs/seeds.yaml)
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

O = Path(GIA + "/model_v8_dev/m2/seb")
M = O / "multistart"
SEEDS = _seeds()["structured_starts"]
DEC = ["SG", "AG", "ANT", "QIC"]
CODES = ["ZON", "AG", "SG", "YAN", "QQG", "QIC", "ANT"]
SC = pd.read_csv(O / "student" / "student_criteria.csv")
CBEST = SC[SC.model == "DD"].set_index("teacher").c_best_DD_PDD.to_dict()


def d_of(seed):
    return O if seed == SEEDS[0] else M / f"s{seed}"


def load(seed):
    d = d_of(seed)
    out = []
    try:
        so = pd.read_csv(d / "student" / "student_oerlemans_dSMB.csv")
        for v, name in (("main", "Oerlemans annual (main)"), ("albedo_free", "Oerlemans annual albedo_free")):
            g = so[so.variant == v]
            out.append(pd.DataFrame(dict(family=name, code=g.code, teacher=g.teacher, member=g.member, dT=g.dSMB_teacher, dS=g.dSMB_student,
                                         loss=g.RMSE_train, rtrain=g.RMSE_train, rv=g.RMSE_val, edge=g.edge.astype(bool))))
    except FileNotFoundError:
        pass
    try:
        lu = pd.read_csv(d / "lupi" / "lupi_members.csv")
        for f in ("L1", "L2", "L2_annual"):
            g = lu[lu.fit == f]
            out.append(pd.DataFrame(dict(family=f"LUPI {f}", code=g.code, teacher=g.teacher, member=g.member, dT=g.dSMB_teacher, dS=g.dSMB_student,
                                         loss=g.J, rtrain=g.RMSE_annual_train, rv=g.RMSE_annual_val, edge=g.edge.astype(bool))))
    except FileNotFoundError:
        pass
    if seed == SEEDS[0]:
        lp = pd.read_csv(O / "lupi_phase" / "lupi_phase_members.csv")
    else:
        fs = sorted((d / "lupi_phase").glob("lupi_phase_*.csv")) if (d / "lupi_phase").exists() else []
        lp = pd.concat([pd.read_csv(f) for f in fs]) if fs else None
    if lp is not None:
        for f, g in lp.groupby("fit"):
            out.append(pd.DataFrame(dict(family=f, code=g.code, teacher=g.teacher, member=g.member, dT=g.dSMB_teacher, dS=g.dSMB_student,
                                         loss=g.J, rtrain=g.RMSE_annual_train, rv=g.RMSE_annual_val, edge=g.edge.astype(bool))))
    if not out:
        return None
    A = pd.concat(out, ignore_index=True)
    A["seed"] = seed
    return A


def sp(x, y):
    return np.nan if (np.unique(x).size < 2 or np.unique(y).size < 2) else spearmanr(x, y).correlation


def crit(g, t):
    g = g.copy()
    g["rel"] = (g.dS - g.dT).abs() / g.dT.abs()
    per = g.groupby("code").apply(lambda x: x.rel[~x.edge].median() if (~x.edge).any() else np.nan)
    per = per.reindex(CODES)
    rv = g.groupby("code").rv.median().dropna()
    rs = {c: sp(g[g.code == c].dS.values, g[g.code == c].dT.values) for c in DEC} if t == "COSIPY" else {}
    nb = sum(1 for r in rs.values() if np.isfinite(r) and r >= 0.6)
    med = np.nanmedian(list(rs.values())) if rs else np.nan
    cv = float(rv.median()) if len(rv) else np.nan
    return dict(n=len(g), a_n_glaciers=int((per < 0.2).sum()), a=("PASS" if (per < 0.2).sum() >= 5 else "FAIL"),
                b_n_glaciers=nb if t == "COSIPY" else np.nan, b=("PASS" if nb >= 3 else "FAIL") if t == "COSIPY" else "n/a",
                c_RMSE_val=cv, c=("PASS" if cv <= CBEST[t] + 1e-12 else "FAIL"),
                spearman_median_4=med, rule_sp_0p5=("PASS" if med >= 0.5 else "FAIL") if t == "COSIPY" else "n/a",
                relerr_median=float(g.groupby("code").rel.median().median()), rtrain_median=float(g.groupby("code").rtrain.median().median()),
                pct_edge=100 * g.edge.mean())


def best_of(A, seeds):
    a = A[A.seed.isin(seeds)].copy()
    a["loss_f"] = a.loss.fillna(np.inf)
    i = a.groupby(["family", "teacher", "code", "member"]).loss_f.idxmin()
    return a.loc[i.values]


A = pd.concat([x for x in (load(s) for s in SEEDS) if x is not None], ignore_index=True)
have = sorted(A.seed.unique())
print(f"seeds available: {len(have)} -> {have}")
rows = []
for (f, t), g in A.groupby(["family", "teacher"]):
    for s in sorted(g.seed.unique()):
        rows.append(dict(family=f, teacher=t, set=f"seed {s}", **crit(g[g.seed == s], t)))
B5, B10 = best_of(A, SEEDS[:5]), best_of(A, SEEDS)
for lab, Bk in (("best of 5", B5), ("best of 10", B10)):
    for (f, t), g in Bk.groupby(["family", "teacher"]):
        rows.append(dict(family=f, teacher=t, set=lab, **crit(g, t)))
R = pd.DataFrame(rows)
# mechanism c1 on best-of-k
for lab in ("best of 5", "best of 10"):
    for base in ("L2_phaseT", "annual_main_phaseT"):
        a = R[(R.set == lab) & (R.family == base) & (R.teacher == "COSIPY")]
        b = R[(R.set == lab) & (R.family == base + "_c1phys") & (R.teacher == "COSIPY")]
        if len(a) and len(b):
            ok_a = b.relerr_median.iloc[0] < a.relerr_median.iloc[0]
            ok_b = b.rtrain_median.iloc[0] > a.rtrain_median.iloc[0]
            R.loc[b.index, "mechanism_c1"] = "supported" if (ok_a and ok_b) else ("partial" if (ok_a or ok_b) else "not supported")
for s in have:
    for base in ("L2_phaseT", "annual_main_phaseT"):
        a = R[(R.set == f"seed {s}") & (R.family == base) & (R.teacher == "COSIPY")]
        b = R[(R.set == f"seed {s}") & (R.family == base + "_c1phys") & (R.teacher == "COSIPY")]
        if len(a) and len(b):
            ok_a, ok_b = b.relerr_median.iloc[0] < a.relerr_median.iloc[0], b.rtrain_median.iloc[0] > a.rtrain_median.iloc[0]
            R.loc[b.index, "mechanism_c1"] = "supported" if (ok_a and ok_b) else ("partial" if (ok_a or ok_b) else "not supported")
M.mkdir(exist_ok=True)
R.to_csv(M / "multistart_criteria.csv", index=False)
# best-fit change 5 -> 10
m = B5.merge(B10, on=["family", "teacher", "code", "member"], suffixes=("_5", "_10"))
ch = m.groupby(["family", "teacher"]).apply(lambda x: pd.Series(dict(n=len(x), frac_best_start_changes=(x.seed_5 != x.seed_10).mean(),
                                                                       median_abs_change_dSMB=(x.dS_10 - x.dS_5).abs().median(),
                                                                       max_abs_change_dSMB=(x.dS_10 - x.dS_5).abs().max(),
                                                                       median_loss_gain=(x.loss_5 - x.loss_10).median()))).reset_index()
ch.to_csv(M / "multistart_bestfit_change.csv", index=False)
pd.concat([B5.assign(best="of 5"), B10.assign(best="of 10")]).to_csv(M / "multistart_members_best.csv", index=False)
# verdict stability across single seeds
st = R[R.set.str.startswith("seed")].groupby(["family", "teacher"]).agg(**{f"n_{v}_PASS": (v, lambda x: int((x == "PASS").sum())) for v in ["a", "b", "c", "rule_sp_0p5"]},
                                                                          n_seeds=("set", "size")).reset_index()
st.to_csv(M / "multistart_verdict_counts.csv", index=False)
pd.set_option("display.width", 250)
print(R[~R.set.str.startswith("seed")].round(3).to_string(index=False))
print(ch.round(3).to_string(index=False))
print(st.to_string(index=False))
