"""SEB_PROJECT, LUPI test (learning using privileged information; Gianella 10-dic; design and criteria written beforehand in REPORTE_SEB.md).
Teacher: the 84 accepted COSIPY members; from each control run (hourly per HRU, local standard time, up to the last VAL day):
daily glacier-wide MB (area-weighted sum of hourly MB), daily glacier-wide noon albedo (area-weighted mean of ALBEDO at local hour-ending
11-14), daily snow cover (area fraction with SNOWHEIGHT > 0.01 m, mean of the day's hours); annual MB from ec_annual_members_cosipy_v21.csv.
Student: the Oerlemans structure of student_oerlemans.py (T and P only, phase by T2), cover = area fraction with S > 0.003 m w.e.
Fits (search over the LHS sets of the principal student, seed 20261210): L1 (main free set, daily loss J), L2 (albedo free, daily loss J;
decides), L2_annual (albedo free, annual loss only). J = RMSE(annual MB)/sd + RMSE(daily MB)/sd + RMSE(daily albedo)/sd + RMSE(daily cover)/sd,
train years / days, sd = the teacher member's train sd. Outputs: dSMB(+2 K), RMSE vs the teacher in its VAL years (annual MB) and VAL days
(daily albedo), edge flags.
Usage: python lupi.py configs/lupi.yaml  -> lupi/teacher_daily.npz (cache), lupi/lupi_members.csv"""
from p2paths import GIA, V8DIR, REPO  # noqa: F401  (configs/paths.yaml)
from p2config import load_yaml  # noqa: E402  (placeholders of configs/ expanded from configs/paths.yaml)
from p2config import member_filter  # noqa: E402  (R3 subset; no effect unless P2_MEMBERS is set)
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr
import yaml
from scipy.stats import qmc

sys.path.insert(0, str(Path(__file__).resolve().parent))
C = load_yaml(sys.argv[1])
SC = load_yaml(C["student_config"])
OUT = Path(C["out_dir"])
OUT.mkdir(parents=True, exist_ok=True)
import student_oerlemans_core as so      # noqa: E402
so.FIX = SC["phase"]

B = Path(GIA + "/benchmark_v8/results")
V8 = Path(V8DIR)
HX = Path(GIA + "/hru_ext_v1")
HRU = Path(GIA + "/hru_v1/hru")
CT = pd.read_csv(B / "cosipy_hru_T2_members_v21.csv")
EC = member_filter(pd.read_csv(B / "ec_annual_members_cosipy_v21.csv"))
S = pd.read_csv(B / "annual_splits.csv")
SPL = pd.read_csv(V8 / "data" / "forzante_v8" / "splits_v8.csv")
AI = pd.read_csv(GIA + "/inputs_albedo_20261202/alpha_ice_obs_v8.csv").set_index("code").alpha_ice_obs


def teacher_daily(c, m):
    f = sorted((HX / "runs_t2" / c / f"m{m:04d}_control" / "data" / "output").glob("*.nc")) or \
        sorted((HX / "runs_t2_v21" / c / f"m{m:04d}_control" / "data" / "output").glob("*.nc"))
    ds = xr.open_dataset(f[0])
    at = pd.read_csv(HRU / f"{c}_hru_attributes.csv").sort_values("hru")
    w = at.area_frac.values / at.area_frac.values.sum()
    t = pd.DatetimeIndex(ds.time.values)
    day = (t - pd.Timedelta(hours=1)).floor("D")
    last = pd.Timestamp(SPL[(SPL.code == c) & (SPL.split == "val")].end.max())
    k = np.asarray(day <= last)
    hr = np.asarray((t - pd.Timedelta(hours=1)).hour + 1)
    mb = pd.Series(ds.MB.values.reshape(len(t), -1)[k] @ w).groupby(day[k]).sum()
    noon = k & np.isin(hr, [11, 12, 13, 14])
    alb = pd.Series(ds.ALBEDO.values.reshape(len(t), -1)[noon] @ w).groupby(day[noon]).mean()
    cov = pd.Series((ds.SNOWHEIGHT.values.reshape(len(t), -1)[k] > 0.01).astype(float) @ w).groupby(day[k]).mean()
    return mb, alb.reindex(mb.index), cov.reindex(mb.index), str(f[0])


def day_split(c, days):
    lab = pd.Series("other", index=days)
    for _, r in SPL[(SPL.code == c) & SPL.split.isin(["train", "val"])].iterrows():
        lab[(days >= pd.Timestamp(r.start)) & (days <= pd.Timestamp(r.end))] = r.split
    return lab.values


rows = []
for c in C["codes"]:
    days, T, R, sw, w, ws = so.forcing(c)
    lab = day_split(c, days)
    inw = days >= ws
    yrs_t = S[(S.code == c) & (S.split == "train")].year.tolist()
    yrs_v = S[(S.code == c) & (S.split == "val")].year.tolist()
    sims = {}
    for fit, F in C["fits"].items():
        V = SC["variants"][F["space"]]
        free, fixed = dict(V["free"]), dict(V.get("fixed", {}))
        if "a_ice" not in free:
            if c in AI.index and c not in ("YAN", "QIC"):
                fixed["a_ice"] = float(AI[c])
            else:
                free["a_ice"] = V["a_ice_if_no_obs"]
        names = list(free)
        U = qmc.LatinHypercube(d=len(names), seed=int(SC["seed"])).random(int(V["nset"]))
        th = {n: free[n][0] + U[:, i] * (free[n][1] - free[n][0]) for i, n in enumerate(names)}
        for kk, v in fixed.items():
            th[kk] = np.full(int(V["nset"]), float(v))
        key = F["space"]
        if key not in sims:
            mb0, al0, cv0 = so.simulate_full(days, T, R, sw, w, th, C["student_cover_swe"])
            mb2 = so.simulate(days, T + 2.0, R, sw, w, th)
            sims[key] = (th, names, free, mb0, al0, cv0, mb2)
        th, names, free, mb0, al0, cv0, mb2 = sims[key]
        ann = lambda mb, y: mb[inw & (days.year == y)].sum(0) * 365.25 / (inw & (days.year == y)).sum()
        rate0, rate2 = mb0[inw].sum(0) * 365.25 / inw.sum(), mb2[inw].sum(0) * 365.25 / inw.sum()
        A0 = {y: ann(mb0, y) for y in yrs_t + yrs_v if (inw & (days.year == y)).sum()}
        for m, g in EC[EC.code == c].groupby("member"):
            tb = g.set_index("year").MB_sim
            tm, ta, tc, fpath = teacher_daily(c, int(m))
            tm, ta, tc = tm.reindex(days), ta.reindex(days), tc.reindex(days)
            ktr = (lab == "train") & inw
            kva = (lab == "val") & inw
            yt = [y for y in yrs_t if y in A0 and np.isfinite(tb.get(y, np.nan))]
            yv = [y for y in yrs_v if y in A0 and np.isfinite(tb.get(y, np.nan))]
            ea = np.array([A0[y] - tb[y] for y in yt])
            r_ann = np.sqrt(np.mean(ea ** 2, 0))
            sd_ann = np.std([tb[y] for y in yt]) if len(yt) > 1 else np.nan
            J = r_ann / sd_ann
            if F["loss"] == "daily":
                for sim, tea in ((mb0, tm), (al0, ta), (cv0, tc)):
                    kk = ktr & np.isfinite(tea.values)
                    sd = np.std(tea.values[kk])
                    J = J + np.sqrt(np.mean((sim[kk] - tea.values[kk][:, None]) ** 2, 0)) / (sd if sd > 0 else np.nan)
            j = int(np.nanargmin(J))
            edge = [n for n in names if min(th[n][j] - free[n][0], free[n][1] - th[n][j]) < 0.02 * (free[n][1] - free[n][0])]
            va = kva & np.isfinite(ta.values)
            d = CT[(CT.code == c) & (CT.member == m)]
            rows.append(dict(fit=fit, space=F["space"], loss=F["loss"], code=c, teacher="COSIPY", member=int(m), dSMB_teacher=float(d.d.iloc[0]),
                             dSMB_student=float(rate2[j] - rate0[j]), J=float(J[j]), RMSE_annual_train=float(r_ann[j]),
                             RMSE_annual_val=float(np.sqrt(np.mean([(A0[y][j] - tb[y]) ** 2 for y in yv]))) if yv else np.nan,
                             RMSE_albedo_daily_val=float(np.sqrt(np.mean((al0[va, j] - ta.values[va]) ** 2))) if va.any() else np.nan,
                             RMSE_albedo_daily_train=float(np.sqrt(np.nanmean((al0[ktr, j] - ta.values[ktr]) ** 2))),
                             RMSE_cover_daily_train=float(np.sqrt(np.nanmean((cv0[ktr, j] - tc.values[ktr]) ** 2))),
                             RMSE_mb_daily_train=float(np.sqrt(np.nanmean((mb0[ktr, j] - tm.values[ktr]) ** 2))),
                             n_train_years=len(yt), n_val_years=len(yv), edge=bool(edge), edge_detail=" ".join(edge), n_free=len(names),
                             **{f"p_{n}": float(th[n][j]) for n in th}))
        print(c, fit, "done", flush=True)
Rr = pd.DataFrame(rows)
Rr["ratio"] = Rr.dSMB_student / Rr.dSMB_teacher
Rr["relerr"] = (Rr.dSMB_student - Rr.dSMB_teacher).abs() / Rr.dSMB_teacher.abs()
Rr.to_csv(OUT / "lupi_members.csv", index=False)
pd.set_option("display.width", 250)
print(Rr.groupby(["fit", "code"])[["relerr", "ratio", "RMSE_annual_val", "RMSE_albedo_daily_val"]].median().round(3).to_string())
print(Rr.groupby("fit").edge.mean().round(2))
