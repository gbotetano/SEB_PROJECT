"""Student Oerlemans, success criteria written beforehand in REPORTE_SEB.md (Gianella 10-dic ~09:55); decided with variant 'main' only.
 (a) relative dSMB(+2 K) error < 20 % in >= 5 of 7 glaciers, counting only members with every parameter inside the bounds (median per glacier;
     a glacier with no such member fails), per teacher;
 (b) within-glacier Spearman student vs teacher >= 0.6 in >= 3 of the 4 deciding glaciers (SG, AG, ANT, QIC; COSIPY members);
 (c) RMSE vs the teacher's MB in its val years (median per glacier, then median over glaciers with val years) not worse than the best of DD and PDD,
     per teacher.
Also the same three numbers for DD and PDD (prueba 0) and for the albedo_free sensitivity. Writes student/student_criteria.csv."""
from p2paths import GIA, V8DIR, REPO  # noqa: F401  (configs/paths.yaml)
from pathlib import Path
import numpy as np
import pandas as pd

O = Path(GIA + "/model_v8_dev/m2/seb")
St = pd.read_csv(O / "student" / "student_oerlemans_dSMB.csv")
SS = pd.read_csv(O / "student" / "student_spearman.csv")
T = pd.read_csv(O / "p0" / "ti_teacher_dSMB.csv")
P0 = pd.read_csv(O / "p0" / "p0_spearman.csv")
DEC = ["SG", "AG", "ANT", "QIC"]
models = {}
for v, g in St.groupby("variant"):
    models[f"student {v}"] = g.rename(columns={"dSMB_student": "d", "RMSE_val": "rv", "edge": "e"})[["code", "teacher", "member", "dSMB_teacher", "d", "rv", "e"]]
models["DD"] = T.rename(columns={"dSMB_DD": "d", "DD_RMSE_val": "rv", "DD_edge": "e"})[["code", "teacher", "member", "dSMB_teacher", "d", "rv", "e"]]
models["PDD"] = T.rename(columns={"dSMB_PDD": "d", "PDD_RMSE_val": "rv", "PDD_edge": "e"})[["code", "teacher", "member", "dSMB_teacher", "d", "rv", "e"]]
sp = {f"student {v}": SS[(SS.variant == v)] for v in St.variant.unique()}
sp["DD"] = P0[P0.student == "dSMB_DD"]
sp["PDD"] = P0[P0.student == "dSMB_PDD"]
rows = []
for name, M in models.items():
    for t, g in M.groupby("teacher"):
        g = g.copy()
        g["rel"] = (g.d - g.dSMB_teacher).abs() / g.dSMB_teacher.abs()
        per = g.groupby("code").apply(lambda x: x.rel[~x.e.astype(bool)].median() if (~x.e.astype(bool)).any() else np.nan)
        na = int((per < 0.2).sum())
        per_all = g.groupby("code").rel.median()
        rv = g.groupby("code").rv.median().dropna()
        s = sp[name]
        s = s[(s.teacher == "COSIPY") & s.code.isin(DEC)] if t == "COSIPY" else s.iloc[0:0]
        nb = int((s.spearman_r >= 0.6).sum()) if len(s) else np.nan
        rows.append(dict(model=name, teacher=t, n_members=len(g), pct_edge=100 * g.e.astype(bool).mean(),
                         a_glaciers_pass_inside_bounds=na, a_passes=" ".join(per.index[per < 0.2]), a_glaciers_pass_any_member=int((per_all < 0.2).sum()),
                         relerr_median_over_glaciers=float(per_all.median()),
                         b_glaciers_r_ge_0p6=nb, b_r=" ".join(f"{c}:{r:.2f}" for c, r in zip(s.code, s.spearman_r)) if len(s) else "",
                         c_RMSE_val_median=float(rv.median()) if len(rv) else np.nan, c_glaciers_with_val=" ".join(rv.index)))
R = pd.DataFrame(rows)
for t in R.teacher.unique():
    best_c = R[(R.teacher == t) & R.model.isin(["DD", "PDD"])].c_RMSE_val_median.min()
    k = R.teacher == t
    R.loc[k, "c_best_DD_PDD"] = best_c
R["verdict_a"] = np.where(R.a_glaciers_pass_inside_bounds >= 5, "PASS", "FAIL")
R["verdict_b"] = np.where(R.teacher == "COSIPY", np.where(R.b_glaciers_r_ge_0p6 >= 3, "PASS", "FAIL"), "n/a (TropSEB: 1-7 members per glacier)")
R["verdict_c"] = np.where(R.c_RMSE_val_median <= R.c_best_DD_PDD + 1e-12, "PASS", "FAIL")
R.to_csv(O / "student" / "student_criteria.csv", index=False)
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 40)
print(R.round(3).to_string(index=False))
