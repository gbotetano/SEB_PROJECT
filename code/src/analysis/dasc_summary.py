"""DASC report: assembles P0, P0b, P1, P2, P3, P4 from the outputs (no fitting here). Test opened 2026-12-10 16:56:51.
Summaries are given twice: equal weight per glacier (mean over glaciers of the per-glacier mean / median) and members pooled.
Writes dasc/P0_cap_ratio.csv, P0b_stopset_ratio.csv, P1_curves_long.csv, P2_series_<CODE>.csv, P3_test_members.csv, P3_test_summary.csv,
P3_test_obs.csv, P4_baseline_obs.csv."""
from p2paths import GIA, V8DIR  # noqa: F401  (configs/paths.yaml)
import sys as _sys
_sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from p2config import seeds as _seeds  # noqa: E402  (configs/seeds.yaml)
import glob
from pathlib import Path
import numpy as np
import pandas as pd

O = Path(GIA + "/model_v8_dev/m2/seb")
OUT = O / "dasc"
SEL = {"ZON": 793, "AG": 113, "SG": 129, "YAN": 35, "QQG": 123, "QIC": 561, "ANT": 795}
H = pd.read_csv(O / "harmonized" / "teacher_dSMB_harmonized.csv").set_index(["code", "member"]).dSMB_teacher_harmonized
REF = pd.read_csv(Path(V8DIR) / "data" / "reference_mb_v8.csv", parse_dates=["start", "end"])
SPL = pd.read_csv(Path(V8DIR) / "data" / "forzante_v8" / "splits_v8.csv", parse_dates=["start", "end"])


def rows(d, pat="*.csv"):
    fs = [f for f in glob.glob(str(O / d / "rows" / pat)) if "_c" not in Path(f).stem.split("_")[-1]]
    return pd.concat([pd.read_csv(f) for f in fs], ignore_index=True) if fs else pd.DataFrame()


def harm_ratio(df):
    df = df.copy()
    df["dT_h"] = [H.loc[(c, int(m))] for c, m in zip(df.code, df.member)]
    df["ratio_h"] = df.dSMB_ml / df.dT_h
    return df


def two_summaries(per_member, col, by=("model",)):
    out = []
    for k, g in per_member.groupby(list(by)):
        k = k if isinstance(k, tuple) else (k,)
        gl = g.groupby("code")[col].median()
        out.append(dict(zip(by, k), metric=col, glacier_equal=float(gl.mean()), glacier_equal_median_of_glaciers=float(gl.median()),
                        members_pooled_median=float(g[col].median()), members_pooled_mean=float(g[col].mean()), n_members=len(g), n_glaciers=g.code.nunique()))
    return out


# ---------------- P0 and P0b
old = harm_ratio(rows("ml_student_stop15", "*_ML1_main*.csv")).assign(version="stop15 (calendar-year stop set), max 60 epochs")
p0 = harm_ratio(rows("ml_student_stop15_e300")).assign(version="stop15 (calendar-year stop set), max 300 epochs [P0]")
p0b = harm_ratio(rows("ml_student_stop15n")).assign(version="stop15n (last 15 % of train days by count, 14-day gap), max 300 epochs [P0b]")
allv = pd.concat([old, p0, p0b], ignore_index=True)
cap = allv.groupby(["version", "model", "code"]).agg(n_runs=("seed", "size"), frac_hit_cap=("epochs_run", lambda x: float(np.nan)), best_epoch_median=("best_epoch", "median")).reset_index()
for v, g in allv.groupby(["version", "model", "code"]):
    mx = 60 if "60" in v[0] else 300
    cap.loc[(cap.version == v[0]) & (cap.model == v[1]) & (cap.code == v[2]), "frac_hit_cap"] = float((g.epochs_run >= mx).mean())
pm = allv.groupby(["version", "model", "code", "member"]).agg(ratio_h=("ratio_h", "median"), r_val_daily=("r_val_daily", "median"),
                                                           RMSE_val_annual=("RMSE_val_annual", "median"), n_stop_days=("n_stop_days", "first"),
                                                           n_train_days=("n_train_days", "first")).reset_index()
glac = pm.groupby(["version", "model", "code"]).agg(ratio_median=("ratio_h", "median"), n_train_days=("n_train_days", "median"), n_stop_days=("n_stop_days", "median")).reset_index()
cap = cap.merge(glac, on=["version", "model", "code"])
cap.to_csv(OUT / "P0_P0b_by_glacier.csv", index=False)
S0 = pd.DataFrame(two_summaries(pm, "ratio_h", ("version", "model")) + two_summaries(pm, "r_val_daily", ("version", "model")))
S0.to_csv(OUT / "P0_P0b_summary.csv", index=False)
# ---------------- P1 curves
h = [pd.read_csv(f) for f in glob.glob(str(O / "ml_student_stop15n" / "hist" / "*_hist.csv"))]
H1 = pd.concat(h, ignore_index=True) if h else pd.DataFrame()
if len(H1):
    H1 = H1[H1.apply(lambda r: SEL.get(r.code) == r.member, axis=1) & H1.seed.isin(_seeds()["curves_shown"])]
fh = [pd.read_csv(f) for f in glob.glob(str(O / "forcingnet_hist" / "*_hist.csv"))]
FH = pd.concat(fh, ignore_index=True) if fh else pd.DataFrame()
C = pd.concat([H1, FH], ignore_index=True)[["model", "code", "member", "seed", "epoch", "loss_train", "loss_stop", "loss_val", "best_epoch"]]
C.to_csv(OUT / "P1_curves_long.csv", index=False)
# ---------------- P2 series
for c, m in SEL.items():
    st = OUT / f"series_struct_{c}.csv"
    if not st.exists():
        continue
    S = pd.read_csv(st, index_col="date", parse_dates=True)
    lab = pd.Series("other", index=S.index)              # split label from train / val / test only (the 'gap' rows of splits_v8 span the val period)
    for _, r in SPL[(SPL.code == c) & SPL.split.isin(["train", "val", "test"])].iterrows():
        lab[(S.index >= r.start) & (S.index <= r.end)] = r.split
    S["split"] = lab.values
    for mod in ("ML1", "ML2"):
        f = O / "ml_student_stop15n" / "pred" / f"{c}_m{m:04d}_{mod}_main.npz"
        if f.exists():
            z = np.load(f)
            d = pd.DatetimeIndex(z["days"])
            for k, arr in (("control", z["control"]), ("T2", z["plus2"])):
                q = np.nanpercentile(arr, [10, 50, 90], axis=0)
                for lab_, row in zip(("p10", "median", "p90"), q):
                    S[f"{mod}_mb_{k}_{lab_}"] = pd.Series(row, index=d).reindex(S.index)
            S[f"{mod}_n_seeds"] = len(z["seeds"])
    S.to_csv(OUT / f"P2_series_{c}.csv")
# ---------------- P3 test vs teacher
st = pd.concat([pd.read_csv(f) for f in glob.glob(str(OUT / "test_structured_*.csv"))], ignore_index=True)
mlr = p0b.rename(columns={"model": "family"})
mlr["family"] = mlr.family + " (stop15n, 300 ep)"
mlr = mlr.rename(columns={"RMSE_test_annual_rate": "RMSE_test_rate", "bias_test_annual_rate": "bias_test_rate"})
cols = ["RMSE_test_daily", "r_test_daily", "RMSE_test_rate", "bias_test_rate"]
A = pd.concat([st[["code", "member", "family", "seed", "is_best_of_10"] + cols], mlr[["code", "member", "family", "seed"] + cols].assign(is_best_of_10=np.nan)], ignore_index=True)
PM = A.groupby(["family", "code", "member"]).agg(**{f"{c}_mean": (c, "mean") for c in cols}, **{f"{c}_sd": (c, "std") for c in cols}, n_runs=("seed", "nunique")).reset_index()
PM.to_csv(OUT / "P3_test_members.csv", index=False)
sm = []
for fam, g in PM.groupby("family"):
    for c in cols:
        gl = g.groupby("code")[f"{c}_mean"].mean()
        sm.append(dict(family=fam, metric=c, glacier_equal_mean=float(gl.mean()), glacier_equal_sd_between_glaciers=float(gl.std()),
                       members_pooled_mean=float(g[f"{c}_mean"].mean()), members_pooled_sd_between_members=float(g[f"{c}_mean"].std()),
                       mean_sd_over_seeds_or_starts=float(g[f"{c}_sd"].mean()), n_members=len(g), n_glaciers=g.code.nunique(), runs_per_member=int(g.n_runs.median())))
pd.DataFrame(sm).to_csv(OUT / "P3_test_summary.csv", index=False)
# ---------------- P3 vs observed (teacher, structured / DD / PDD; ML1 / ML2 only for the 7 selected members from saved predictions)
tob = pd.concat([pd.read_csv(f) for f in glob.glob(str(OUT / "test_obs_teacher_*.csv"))], ignore_index=True)
so_ = st.groupby(["family", "code", "member"]).agg(n_obs_years=("n_obs_years", "first"), RMSE_obs_mean=("RMSE_obs", "mean"), RMSE_obs_sd=("RMSE_obs", "std"),
                                                    bias_obs_mean=("bias_obs", "mean")).reset_index()
mlo = []
for c, m in SEL.items():
    segs = [(r.start, r.end) for _, r in SPL[(SPL.code == c) & (SPL.split == "test")].iterrows()]
    for mod in ("ML1", "ML2"):
        f = O / "ml_student_stop15n" / "pred" / f"{c}_m{m:04d}_{mod}_main.npz"
        if not f.exists():
            continue
        z = np.load(f)
        d = pd.DatetimeIndex(z["days"])
        errs = []
        for _, r in REF[REF.code == c].iterrows():
            ov = sum(max(0, (min(r.end, e) - max(r.start, s)).days) for s, e in segs)
            ks = (d >= r.start) & (d < r.end)
            if ov / (r.end - r.start).days >= 0.5 and ks.sum() >= 300:
                errs.append(z["control"][:, ks].sum(1) * 365.25 / ks.sum() - r.mb_mwe)
        if errs:
            E = np.array(errs)
            rm = np.sqrt(np.mean(E ** 2, 0))
            mlo.append(dict(family=f"{mod} (stop15n, 300 ep)", code=c, member=m, n_obs_years=E.shape[0], RMSE_obs_mean=float(rm.mean()), RMSE_obs_sd=float(rm.std(ddof=1)),
                            bias_obs_mean=float(E.mean())))
OB = pd.concat([tob.rename(columns={"model": "family", "RMSE_obs": "RMSE_obs_mean", "bias_obs": "bias_obs_mean"}), so_, pd.DataFrame(mlo)], ignore_index=True)
OB.to_csv(OUT / "P3_test_obs.csv", index=False)
# ---------------- P4
B4 = pd.concat([pd.read_csv(f) for f in glob.glob(str(OUT / "baseline_obs_*.csv"))], ignore_index=True)
B4.to_csv(OUT / "P4_baseline_obs.csv", index=False)
pd.set_option("display.width", 250)
print(cap.round(3).to_string(index=False))
print(S0[S0.metric == "ratio_h"].round(3).to_string(index=False))
print(pd.DataFrame(sm)[lambda d: d.metric.isin(["RMSE_test_daily", "r_test_daily"])].round(3).to_string(index=False))
print(OB.groupby("family").agg(n=("member", "size"), RMSE=("RMSE_obs_mean", "mean"), bias=("bias_obs_mean", "mean")).round(3).to_string())
