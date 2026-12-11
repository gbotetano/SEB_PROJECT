"""SEB_PROJECT, single scorecard for ALL students (Gianella 10-dic), by glacier x teacher x student, from the per-member CSVs already written:
  p0/ti_teacher_dSMB.csv (DD, PDD), student/student_oerlemans_dSMB.csv (Oerlemans annual main and albedo_free), lupi/lupi_members.csv
  (L1, L2, L2_annual), lupi_phase/lupi_phase_members.csv (teacher-phase and physical-c1 versions) -- since the seed rule: the BEST OF 10
  LHS starts per member from multistart/multistart_members_best.csv, ml_student/rows/*.csv (ML1, ML2; MEDIAN over
  the seeds of each member, Gianella's seed rule), diag_terms/compensation_members.csv (C and dominant term).
Metrics: level = median ratio and median relative error of dSMB(+2 K) (only +2 K teacher runs exist: +1 and +4 K not available);
order = Spearman(student, teacher) over members with a 90 % percentile bootstrap CI (2000 resamples, seed 20261210; decides if n >= 10);
spread = sd(student dSMB) / sd(teacher dSMB) over members; why = median C and the most frequent dominant term; past = median RMSE of the
annual MB vs the teacher in the VAL years (bias and r only where the annual predictions were saved: ML students); physical consistency =
dSMB(+2) < 0 in every member. Row code ALL = pooled over glaciers (ratio/relerr medians over all members; Spearman = median of the glaciers
that decide). Writes seb/scorecard/students_scorecard.csv."""
from p2paths import GIA, V8DIR, REPO  # noqa: F401  (configs/paths.yaml)
import sys as _sys
_sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from p2config import seeds as _seeds  # noqa: E402  (configs/seeds.yaml)
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

P = Path(GIA + "/model_v8_dev/m2/seb")
(P / "scorecard").mkdir(exist_ok=True)
L = []
ti = pd.read_csv(P / "p0" / "ti_teacher_dSMB.csv")
for s, col, rm in (("DD", "dSMB_DD", "DD_RMSE_val"), ("PDD", "dSMB_PDD", "PDD_RMSE_val")):
    L.append(pd.DataFrame(dict(student=s, code=ti.code, teacher=ti.teacher, member=ti.member, dS=ti[col], dT=ti.dSMB_teacher, RMSE_val=ti[rm], comp=f"{s} (prueba 0)")))
# structured students: BEST OF 10 LHS starts per member (seed rule; multistart/multistart_members_best.csv, lowest train loss)
MB10 = pd.read_csv(P / "multistart" / "multistart_members_best.csv")
MB10 = MB10[MB10.best == "of 10"]
FAM = {"Oerlemans annual (main)": ("Oerlemans annual (main)", "student annual principal"),
       "Oerlemans annual albedo_free": ("Oerlemans annual albedo_free", None),
       "LUPI L1": ("LUPI L1", "student L1"), "LUPI L2": ("LUPI L2", "student L2"), "LUPI L2_annual": ("LUPI L2_annual", None),
       "L2_phaseT": ("L2_phaseT", "student L2_phaseT"), "annual_main_phaseT": ("annual_main_phaseT", "student annual_main_phaseT"),
       "L2_phaseT_c1phys": ("L2_phaseT_c1phys", "student L2_phaseT_c1phys"), "annual_main_phaseT_c1phys": ("annual_main_phaseT_c1phys", "student annual_main_phaseT_c1phys")}
for fam, (name, comp) in FAM.items():
    g = MB10[MB10.family == fam]
    L.append(pd.DataFrame(dict(student=name, code=g.code, teacher=g.teacher, member=g.member, dS=g.dS, dT=g.dT, RMSE_val=g.rv, comp=comp,
                               chosen_seed=g.seed)))
import re
for mldir, suffix in (("ml_student", " (stop on val: leaks into val metrics)"), ("ml_student_stop15", " (stop on last 15 % of train)")):
    rows = sorted(f for f in (P / mldir / "rows").glob("*.csv") if not re.search(r"_c[0-9]+\.csv$", f.name))   # _c<k> = convergence-curve chunks
    if not rows:
        continue
    ml = pd.concat([pd.read_csv(f) for f in rows])
    ml.to_csv(P / mldir / "ml_student_seeds.csv", index=False)
    g = ml.groupby(["model", "variant", "code", "member"]).agg(dS=("dSMB_ml", "median"), dT=("dSMB_teacher", "first"), RMSE_val=("RMSE_val_annual", "median"),
                                                               bias_val=("bias_val_annual", "median"), r_val=("r_val_annual", "median"), n_seeds=("seed", "nunique"),
                                                               dS_seed_sd=("dSMB_ml", "std"), frac_out=("frac_days_T2_above_train_max", "first")).reset_index()
    g["student"] = g.model + np.where(g.variant == "main", "", " doy") + suffix
    g["teacher"] = "COSIPY"
    g["comp"] = None
    L.append(g[["student", "code", "teacher", "member", "dS", "dT", "RMSE_val", "bias_val", "r_val", "comp"]])
mm = P / "ml_multi_e200" / "ml_multi_members.csv"
if mm.exists():
    g = pd.read_csv(mm).rename(columns={"heldout": "code"})
    L.append(pd.DataFrame(dict(student="ML1 multi-glacier (leave glacier out)", code=g.code, teacher="COSIPY", member=g.member, dS=g.dS, dT=g.dT, comp=None)))
A = pd.concat(L, ignore_index=True)
import os
HARM = os.environ.get("HARMONIZED") == "1"      # Gianella 10-dic: COSIPY teacher dSMB recomputed on the students' window (harmonized/)
if HARM:
    H = pd.read_csv(P / "harmonized" / "teacher_dSMB_harmonized.csv")[["code", "member", "dSMB_teacher_harmonized"]]
    A = A.merge(H, on=["code", "member"], how="left")
    k = (A.teacher == "COSIPY") & A.dSMB_teacher_harmonized.notna()
    assert k.sum() == (A.teacher == "COSIPY").sum()
    A.loc[k, "dT"] = A.loc[k, "dSMB_teacher_harmonized"]
CM = pd.read_csv(P / "diag_terms" / "compensation_members.csv")
A = A.merge(CM[["code", "model", "member", "C", "dominant"]].rename(columns={"model": "comp"}), on=["code", "comp", "member"], how="left")
A.loc[A.teacher != "COSIPY", ["C", "dominant"]] = np.nan          # C was computed against the COSIPY teacher's terms only
# C and the dominant term exist only for the fits of LHS seed 20261210 (diag_terms / compensation were not re-run for the best-of-10 fits):
# kept as a property of the student structure and flagged in the column C_source
A["C_source"] = np.where(A.C.notna(), np.where(A.student.isin(["DD", "PDD"]), "deterministic fit", f"fit of LHS seed {_seeds()['structured_starts'][0]}"), "")
rng = np.random.default_rng(_seeds()["bootstrap"])


def sp_ci(x, y):
    n = len(x)
    if n < 3 or np.std(x) == 0 or np.std(y) == 0:
        return np.nan, np.nan, np.nan
    r = spearmanr(x, y)[0]
    bs = []
    for _ in range(2000):
        i = rng.integers(0, n, n)
        if np.std(x[i]) > 0 and np.std(y[i]) > 0:
            bs.append(spearmanr(x[i], y[i])[0])
    return r, np.nanpercentile(bs, 5), np.nanpercentile(bs, 95)


out = []
for (s, te), gg in A.groupby(["student", "teacher"], sort=False):
    per = []
    for c, g in gg.groupby("code"):
        x, y = g.dS.values.astype(float), g.dT.values.astype(float)
        r, lo, hi = sp_ci(x, y)
        d = dict(student=s, teacher=te, code=c, n=len(g), ratio_dSMB2_median=np.median(x / y), relerr_dSMB2_median=np.median(np.abs(x - y) / np.abs(y)),
                 spearman=r, ci90_lo=lo, ci90_hi=hi, spearman_decides=len(g) >= 10,
                 sd_ratio=np.std(x, ddof=1) / np.std(y, ddof=1) if len(g) > 1 else np.nan,
                 C_median=g.C.median(), dominant_mode=g.dominant.mode().iloc[0] if g.dominant.notna().any() else np.nan,
                 RMSE_val_median=g.RMSE_val.median(), bias_val_median=g.bias_val.median() if "bias_val" in g else np.nan,
                 r_val_median=g.r_val.median() if "r_val" in g else np.nan, all_dSMB2_negative=bool((x < 0).all()), n_dSMB2_nonnegative=int((x >= 0).sum()))
        per.append(d)
        out.append(d)
    x, y = gg.dS.values.astype(float), gg.dT.values.astype(float)
    dec = [d["spearman"] for d in per if d["spearman_decides"] and np.isfinite(d["spearman"])]
    common = dict(student=s, teacher=te, n=len(gg), C_median=gg.C.median(), dominant_mode=gg.dominant.mode().iloc[0] if gg.dominant.notna().any() else np.nan,
                  bias_val_median=gg.bias_val.median() if "bias_val" in gg else np.nan, r_val_median=gg.r_val.median() if "r_val" in gg else np.nan,
                  all_dSMB2_negative=bool((x < 0).all()), n_dSMB2_nonnegative=int((x >= 0).sum()))
    if not HARM:
        out.append(dict(common, code="ALL", ratio_dSMB2_median=np.median(x / y), relerr_dSMB2_median=np.median(np.abs(x - y) / np.abs(y)),
                        spearman=np.median(dec) if dec else np.nan, spearman_decides=len(dec) > 0,
                        sd_ratio=np.median([d["sd_ratio"] for d in per if np.isfinite(d["sd_ratio"])]), RMSE_val_median=gg.RMSE_val.median()))
    else:
        # (i) members pooled: every member weighs the same (glaciers with many members dominate); order and spread are within-glacier only -> not pooled
        out.append(dict(common, code="ALL_members_pooled", ratio_dSMB2_median=np.median(x / y), relerr_dSMB2_median=np.median(np.abs(x - y) / np.abs(y)),
                        spearman=np.nan, spearman_decides=False, sd_ratio=np.nan, RMSE_val_median=gg.RMSE_val.median()))
        # (ii) equal weight per glacier: median over glaciers of the per-glacier medians; Spearman = median of the deciding glaciers (n >= 10)
        out.append(dict(common, code="ALL_glacier_equal", ratio_dSMB2_median=np.median([d["ratio_dSMB2_median"] for d in per]),
                        relerr_dSMB2_median=np.median([d["relerr_dSMB2_median"] for d in per]), spearman=np.median(dec) if dec else np.nan,
                        spearman_decides=len(dec) > 0, sd_ratio=np.median([d["sd_ratio"] for d in per if np.isfinite(d["sd_ratio"])]),
                        RMSE_val_median=np.nanmedian([d["RMSE_val_median"] for d in per]) if any(np.isfinite(d["RMSE_val_median"]) for d in per) else np.nan))
O = pd.DataFrame(out)
O.insert(3, "level_available", "+2 K only (no +1 / +4 K teacher runs)")
O.insert(4, "teacher_dSMB_version", "harmonized (window start - last val day, as the students)" if HARM else "column d of cosipy_hru_T2_members_v21 (full v8 window)")
O.to_csv(P / "scorecard" / ("students_scorecard_v2_harmonized.csv" if HARM else "students_scorecard.csv"), index=False)
pd.set_option("display.width", 250)
print(O[O.code.str.startswith("ALL")].drop(columns=["level_available"]).round(2).to_string(index=False))
