"""Rigor additions (Gianella 10-dic ~14:00; design written beforehand in REPORTE_SEB.md):
 3) paired differences between students on the same teacher member, hierarchical bootstrap (glaciers, then members within glacier), 5000
    replicates, 90 % CI, seed 20261210; effect = mean paired difference of the relative dSMB(+2) error and of the ratio. No p-values.
 4) threshold sensitivity of criteria (a) (relerr < 10 / 20 / 30 % in >= 5 of 7 glaciers, members inside the bounds) and (b) (Spearman >=
    0.5 / 0.6 / 0.7 in >= 3 of SG, AG, ANT, QIC).
 5) distribution of dSMB over the 10 LHS starts of each structured student (median, p10-p90 per member).
Teacher COSIPY. Writes scorecard/paired_differences.csv, scorecard/threshold_sensitivity.csv, multistart/multistart_dSMB_distribution.csv."""
from p2paths import GIA  # noqa: F401  (configs/paths.yaml)
import sys as _sys
_sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from p2config import seeds as _seeds  # noqa: E402  (configs/seeds.yaml)
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

O = Path(GIA + "/model_v8_dev/m2/seb")
CODES = ["ZON", "AG", "SG", "YAN", "QQG", "QIC", "ANT"]
DEC = ["SG", "AG", "ANT", "QIC"]
SEEDS = _seeds()["structured_starts"]
# ---------- all starts of the structured students
rows = []
for s in SEEDS:
    d = O if s == SEEDS[0] else O / "multistart" / f"s{s}"
    so = pd.read_csv(d / "student" / "student_oerlemans_dSMB.csv")
    so = so[so.teacher == "COSIPY"]
    for v, nm in (("main", "Oerlemans annual (main)"), ("albedo_free", "Oerlemans annual albedo_free")):
        g = so[so.variant == v]
        rows.append(pd.DataFrame(dict(student=nm, code=g.code, member=g.member, dS=g.dSMB_student, dT=g.dSMB_teacher, edge=g.edge.astype(bool), seed=s)))
    lu = pd.read_csv(d / "lupi" / "lupi_members.csv")
    for f in ("L1", "L2", "L2_annual"):
        g = lu[lu.fit == f]
        rows.append(pd.DataFrame(dict(student=f"LUPI {f}", code=g.code, member=g.member, dS=g.dSMB_student, dT=g.dSMB_teacher, edge=g.edge.astype(bool), seed=s)))
    lp = pd.read_csv(O / "lupi_phase" / "lupi_phase_members.csv") if s == SEEDS[0] else pd.concat([pd.read_csv(f) for f in sorted((d / "lupi_phase").glob("lupi_phase_*.csv"))])
    for f, g in lp.groupby("fit"):
        rows.append(pd.DataFrame(dict(student=f, code=g.code, member=g.member, dS=g.dSMB_student, dT=g.dSMB_teacher, edge=g.edge.astype(bool), seed=s)))
ALL = pd.concat(rows, ignore_index=True)
import os
HARM = os.environ.get("HARMONIZED") == "1"
SUF = "_v2_harmonized" if HARM else ""
HT = pd.read_csv(O / "harmonized" / "teacher_dSMB_harmonized.csv").set_index(["code", "member"]).dSMB_teacher_harmonized if HARM else None


def harm(df):
    if not HARM:
        return df
    df = df.copy()
    df["dT"] = [HT.loc[(c, int(m))] for c, m in zip(df.code, df.member)]
    return df


ALL = harm(ALL)
ALL["ratio"] = ALL.dS / ALL.dT
Dd = ALL.groupby(["student", "code", "member"]).agg(n_starts=("seed", "nunique"), dT=("dT", "first"), dS_median=("dS", "median"), dS_p10=("dS", lambda x: x.quantile(.1)),
                                                     dS_p90=("dS", lambda x: x.quantile(.9)), ratio_median=("ratio", "median"), ratio_p10=("ratio", lambda x: x.quantile(.1)),
                                                     ratio_p90=("ratio", lambda x: x.quantile(.9))).reset_index()
Dd.to_csv(O / "multistart" / f"multistart_dSMB_distribution{SUF}.csv", index=False)
# ---------- member tables per student (best of 10 / deterministic / median over seeds)
MB = pd.read_csv(O / "multistart" / "multistart_members_best.csv")
MB = MB[(MB.best == "of 10") & (MB.teacher == "COSIPY")]
T = {f: g.rename(columns={"family": "student"})[["code", "member", "dS", "dT", "edge"]] for f, g in MB.groupby("family")}
TI = pd.read_csv(O / "p0" / "ti_teacher_dSMB.csv")
TI = TI[TI.teacher == "COSIPY"]
T["DD"] = TI.rename(columns={"dSMB_DD": "dS", "dSMB_teacher": "dT", "DD_edge": "edge"})[["code", "member", "dS", "dT", "edge"]]
T["PDD"] = TI.rename(columns={"dSMB_PDD": "dS", "dSMB_teacher": "dT", "PDD_edge": "edge"})[["code", "member", "dS", "dT", "edge"]]
ML = pd.read_csv(O / "ml_student" / "ml_members_seeds.csv")
for (mo, v), g in ML.groupby(["model", "variant"]):
    T[mo + ("" if v == "main" else " doy") + " (stop on val)"] = g.rename(columns={"dSMB_ml_median": "dS", "dSMB_teacher": "dT"}).assign(edge=False)[["code", "member", "dS", "dT", "edge"]]
mm = O / "ml_multi_e200" / "ml_multi_members.csv"
if mm.exists():
    g = pd.read_csv(mm)
    T["ML1 multi-glacier (LOGO)"] = g.rename(columns={"heldout": "code"}).assign(edge=False)[["code", "member", "dS", "dT", "edge"]]
ms = O / "ml_student_stop15" / "ml_members_seeds.csv"
if ms.exists():
    g = pd.read_csv(ms)
    for mo, h in g.groupby("model"):
        T[f"{mo} (stop on train 15 %)"] = h.rename(columns={"dSMB_ml_median": "dS", "dSMB_teacher": "dT"}).assign(edge=False)[["code", "member", "dS", "dT", "edge"]]
for k in T:
    T[k] = harm(T[k])
    T[k] = T[k].assign(rel=(T[k].dS - T[k].dT).abs() / T[k].dT.abs(), ratio=T[k].dS / T[k].dT)
# ---------- 4) threshold sensitivity
ts = []
for name, g in T.items():
    per_in = g.groupby("code").apply(lambda x: x.rel[~x.edge.astype(bool)].median() if (~x.edge.astype(bool)).any() else np.nan).reindex(CODES)
    sp = {c: (spearmanr(h.dS, h.dT).correlation if len(h) > 2 else np.nan) for c, h in g.groupby("code") if c in DEC}
    d = dict(student=name)
    for th in (0.10, 0.20, 0.30):
        n = int((per_in < th).sum())
        d[f"a_relerr_lt_{int(th * 100)}pct_n_glaciers"], d[f"a_{int(th * 100)}pct"] = n, "PASS" if n >= 5 else "FAIL"
    for th in (0.5, 0.6, 0.7):
        n = sum(1 for r in sp.values() if np.isfinite(r) and r >= th)
        d[f"b_spearman_ge_{th}_n_glaciers"], d[f"b_{th}"] = n, "PASS" if n >= 3 else "FAIL"
    ts.append(d)
TS = pd.DataFrame(ts)
TS.to_csv(O / "scorecard" / f"threshold_sensitivity{SUF}.csv", index=False)
# ---------- 3) paired differences, hierarchical bootstrap
PAIRS = [("L2_phaseT_c1phys", "L2_phaseT", "c1 physical - c1 free (L2, teacher phase)"),
         ("annual_main_phaseT_c1phys", "annual_main_phaseT", "c1 physical - c1 free (annual, teacher phase)"),
         ("L2_phaseT", "LUPI L2", "teacher phase - T2 phase (L2)"),
         ("annual_main_phaseT", "Oerlemans annual (main)", "teacher phase - T2 phase (annual)"),
         ("LUPI L2", "Oerlemans annual (main)", "LUPI L2 (daily privileged) - annual student"),
         ("LUPI L1", "Oerlemans annual (main)", "LUPI L1 - annual student"),
         ("Oerlemans annual (main)", "DD", "Oerlemans annual - DD"),
         ("ML1 multi-glacier (LOGO)", "ML1 (stop on val)", "ML multi-glacier - ML1 single glacier"),
         ("ML1 doy (stop on val)", "ML1 (stop on val)", "ML1 doy - ML1"),
         ("ML1 (stop on train 15 %)", "ML1 (stop on val)", "ML1 stop on train - stop on val"),
         ("ML2 (stop on train 15 %)", "ML2 (stop on val)", "ML2 stop on train - stop on val")]
rng = np.random.default_rng(_seeds()["bootstrap"])
pr = []
for a, b, lab in PAIRS:
    if a not in T or b not in T:
        pr.append(dict(pair=lab, A=a, B=b, note="not available"))
        continue
    m = T[a].merge(T[b], on=["code", "member"], suffixes=("_A", "_B"))
    m["d_rel"], m["d_ratio"] = m.rel_A - m.rel_B, m.ratio_A - m.ratio_B
    groups = {c: g[["d_rel", "d_ratio"]].values for c, g in m.groupby("code")}
    cs = list(groups)
    bs = np.empty((5000, 2))
    bsg = np.empty((5000, 2))                           # equal weight per glacier: mean over glaciers of the glacier means
    for r in range(5000):
        pick = rng.choice(len(cs), len(cs))
        parts = [groups[cs[i]][rng.integers(0, len(groups[cs[i]]), len(groups[cs[i]]))] for i in pick]
        bs[r] = np.concatenate(parts).mean(0)
        bsg[r] = np.mean([p_.mean(0) for p_ in parts], 0)
    geq = np.mean([g_.mean(0) for g_ in groups.values()], 0)
    pr.append(dict(pair=lab, A=a, B=b, n_members=len(m), n_glaciers=len(cs), effect_d_relerr=m.d_rel.mean(), ci90_d_relerr=f"[{np.percentile(bs[:, 0], 5):.3f}, {np.percentile(bs[:, 0], 95):.3f}]",
                   effect_d_ratio=m.d_ratio.mean(), ci90_d_ratio=f"[{np.percentile(bs[:, 1], 5):.3f}, {np.percentile(bs[:, 1], 95):.3f}]",
                   median_d_relerr=m.d_rel.median(), median_d_ratio=m.d_ratio.median(),
                   glacier_equal_d_relerr=geq[0], glacier_equal_ci90_d_relerr=f"[{np.percentile(bsg[:, 0], 5):.3f}, {np.percentile(bsg[:, 0], 95):.3f}]",
                   glacier_equal_d_ratio=geq[1], glacier_equal_ci90_d_ratio=f"[{np.percentile(bsg[:, 1], 5):.3f}, {np.percentile(bsg[:, 1], 95):.3f}]"))
PR = pd.DataFrame(pr)
PR = PR.rename(columns={"effect_d_relerr": "members_pooled_d_relerr", "ci90_d_relerr": "members_pooled_ci90_d_relerr", "effect_d_ratio": "members_pooled_d_ratio",
                        "ci90_d_ratio": "members_pooled_ci90_d_ratio"}) if HARM else PR
PR.to_csv(O / "scorecard" / f"paired_differences{SUF}.csv", index=False)
pd.set_option("display.width", 260)
print(PR.round(3).to_string(index=False))
print(TS.to_string(index=False))
print(Dd.groupby("student").agg(width_p90_p10_median=("dS_p90", "median")).round(2).to_string())
w = Dd.assign(width=Dd.dS_p90 - Dd.dS_p10, rw=Dd.ratio_p90 - Dd.ratio_p10).groupby("student")[["ratio_median", "width", "rw"]].median()
print(w.round(2).to_string())
