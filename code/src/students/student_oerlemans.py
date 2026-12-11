"""SEB_PROJECT, first student with physical structure (Gianella 10-dic, optional item 5; revised the same day): simplified energy balance in
the spirit of Oerlemans (2001), forced ONLY by T and P (no RH, no pressure) plus the potential radiation from geometry:
  daily melt = max(0, (1 - alpha) tau SW_pot + c0 + c1 T) x 86400 / (rho_w L_f)            (m w.e.)
  SW_pot = top-of-atmosphere shortwave on the HRU slope / aspect (daily mean of hourly values, NOAA solar position), geometry only
  phase: snow fraction = 1 / (1 + exp((T - 2.42) / 0.91))   (phase_T50_fit_v8.csv, row ALL / T2)
  snow albedo with age and depth: alpha_snow = a_firn + (a_fresh - a_firn) exp(-age / t*), age = days since a snowfall >= 1 mm w.e.;
                                  alpha = a_ice + (alpha_snow - a_ice) (1 - exp(-S / d*)), S = snow store (m w.e.); melt takes snow first.
Variants (configs/student_oerlemans.yaml):
  main (minimal): free c0, c1, pf, tau (wide physical bounds); fixed a_ice = observed per glacier (alpha_ice_obs_v8.csv; YAN and QIC have
        no usable value -> a_ice free in [0.10, 0.50] there), a_fresh = 0.79, d* = 0.0064 m w.e., a_firn = 0.694 and t* = 8.72 d (member 577
        of the frozen baseline, config_577.json); sources in the config.
  albedo_free (sensitivity only): a_ice, a_fresh, a_firn, t*, d* also free.
Same teachers, same calibration (annual glacier-wide MB of the teacher member over the TRAIN years) and same +2 K (T + 2) as prueba 0;
out of sample: RMSE vs the teacher's MB in the VAL years. Calibration = search over an LHS sample (seed in the config) simulated once per
glacier for control and +2 K; edge = a calibrated value within 2 % of its range from a bound.
Usage: python student_oerlemans.py <config.yaml>  -> <out>/student_<variant>_dSMB.csv and student_summary.csv"""
from p2paths import GIA, V8DIR, REPO  # noqa: F401  (configs/paths.yaml)
import sys as _sys
_sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from p2config import seeds as _seeds  # noqa: E402  (configs/seeds.yaml)
from p2config import member_filter  # noqa: E402  (R3 subset; no effect unless P2_MEMBERS is set)
from p2config import load_yaml  # noqa: E402  (placeholders of configs/ expanded from configs/paths.yaml)
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr
import yaml
from scipy.stats import qmc

C = load_yaml(sys.argv[1])
OUT = Path(C["out_dir"])
OUT.mkdir(parents=True, exist_ok=True)
B = Path(GIA + "/benchmark_v8/results")
V8 = Path(V8DIR)
HRU = Path(GIA + "/hru_v1/hru")
TS = Path(GIA + "/model_v8_dev/m2/tropseb/out")
TZ = {"ZON": -4, "AG": -5, "SG": -5, "YAN": -5, "QQG": -5, "QIC": -5, "ANT": -5}
S0, RLF = 1361.0, 1000.0 * 3.34e5
FIX = C["phase"]
S = pd.read_csv(B / "annual_splits.csv")
SPL = pd.read_csv(V8 / "data" / "forzante_v8" / "splits_v8.csv")
W = pd.read_csv(V8 / "results" / "v8_forcing_windows.csv").set_index("code")
EC = member_filter(pd.read_csv(B / "ec_annual_members_cosipy_v21.csv"))
CT = pd.read_csv(B / "cosipy_hru_T2_members_v21.csv")
EQ = member_filter(pd.read_csv(TS / "benchmark500" / "equifinality_dSMB_members_main.csv"), keep_none=True)
AN = pd.read_csv(TS / "sel500" / "member_annual.csv")


def sw_pot_daily(t_local, tz, lat, lon, slope, aspect):
    """daily mean TOA shortwave on a slope (W m-2); t_local hour-ending local stamps; aspect degrees from north, clockwise."""
    tu = t_local - pd.Timedelta(minutes=30) - pd.Timedelta(hours=tz)                # mid-hour, UTC
    n = tu.dayofyear.values
    g = 2 * np.pi * (n - 1 + (tu.hour.values - 12) / 24) / 365
    dec = 0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g) - 0.006758 * np.cos(2 * g) + 0.000907 * np.sin(2 * g) - 0.002697 * np.cos(3 * g) + 0.00148 * np.sin(3 * g)
    eot = 229.18 * (0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g) - 0.014615 * np.cos(2 * g) - 0.040849 * np.sin(2 * g))   # minutes (NOAA)
    st = tu.hour.values * 60 + tu.minute.values + eot + 4 * lon                    # true solar time, minutes
    H = np.radians(st / 4 - 180)
    ph = np.radians(lat)
    cz = np.sin(ph) * np.sin(dec) + np.cos(ph) * np.cos(dec) * np.cos(H)
    sz = np.sqrt(np.clip(1 - cz ** 2, 0, 1))
    az = np.arctan2(np.sin(H), np.cos(H) * np.sin(ph) - np.tan(dec) * np.cos(ph)) + np.pi    # from north, clockwise
    b, a = np.radians(slope), np.radians(aspect)
    ci = cz * np.cos(b) + sz * np.sin(b) * np.cos(az - a)
    e0 = 1 + 0.033 * np.cos(2 * np.pi * n / 365)
    sw = np.where(cz > 0, S0 * e0 * np.clip(ci, 0, None), 0.0)
    return sw


def forcing(c):
    ds = xr.open_dataset(HRU / f"{c}_hru_forcing.nc")
    t = pd.DatetimeIndex(ds.time.values)
    day = (t - pd.Timedelta(hours=1)).floor("D")
    last = pd.Timestamp(SPL[(SPL.code == c) & (SPL.split == "val")].end.max())
    k = np.asarray(day <= last)
    at = pd.read_csv(HRU / f"{c}_hru_attributes.csv").sort_values("hru")
    g = lambda v: pd.DataFrame(ds[v].values[k]).groupby(day[k])
    T = g("T2").mean().values - 273.15
    R = g("RRR").sum().values
    sw = np.column_stack([pd.Series(sw_pot_daily(t[k], TZ[c], float(r.lat), float(r.lon), float(r.slope_mean), float(r.aspect_circmean))).groupby(day[k]).mean().values
                          for _, r in at.iterrows()])
    days = g("T2").mean().index
    ws = (pd.Timestamp(W.loc[c, "window_start"]) + pd.Timedelta(hours=TZ[c])).floor("D")
    return days, T, R, sw, at.area_frac.values / at.area_frac.values.sum(), ws


def simulate(days, T, R, sw, w, th):
    """th: dict of [nset] arrays (pf, c0, c1, tau, a_ice, a_fresh, a_firn, t_star, d_star); glacier-wide daily MB [days, nset] (m w.e.)."""
    ns, nh = len(th["pf"]), T.shape[1]
    fs = 1 / (1 + np.exp((T - FIX["T50_T2"]) / FIX["T50_T2_scale"]))
    col = lambda k: th[k][:, None]
    Sn = np.zeros((ns, nh))
    age = np.full((ns, nh), 30.0)
    out = np.zeros((len(days), ns))
    for t in range(len(days)):
        snow = col("pf") * R[t][None, :] * fs[t][None, :] / 1000.0
        Sn += snow
        age = np.where(snow >= 0.001, 0.0, age + 1.0)
        a_s = col("a_firn") + (col("a_fresh") - col("a_firn")) * np.exp(-age / col("t_star"))
        alb = col("a_ice") + (a_s - col("a_ice")) * (1 - np.exp(-Sn / col("d_star")))
        q = (1 - alb) * col("tau") * sw[t][None, :] + col("c0") + col("c1") * T[t][None, :]
        melt = np.maximum(q, 0.0) * 86400.0 / RLF
        Sn -= np.minimum(Sn, melt)
        out[t] = (snow - melt) @ w
    return out


def rates(days, mb, years, ws):
    inw = days >= ws
    return ({y: mb[inw & (days.year == y)].sum(0) * 365.25 / (inw & (days.year == y)).sum() for y in years if (inw & (days.year == y)).sum()},
            mb[inw].sum(0) * 365.25 / inw.sum())


AI = pd.read_csv(GIA + "/inputs_albedo_20261202/alpha_ice_obs_v8.csv").set_index("code").alpha_ice_obs
allrows = []
for vname, V in C["variants"].items():
    for c in C["codes"]:
        free = dict(V["free"])
        fixed = dict(V.get("fixed", {}))
        if "a_ice" not in free:
            if c in AI.index and c not in ("YAN", "QIC"):
                fixed["a_ice"] = float(AI[c])
            else:
                free["a_ice"] = V["a_ice_if_no_obs"]
        names = list(free)
        U = qmc.LatinHypercube(d=len(names), seed=int(C["seed"])).random(int(V["nset"]))
        th = {n: free[n][0] + U[:, i] * (free[n][1] - free[n][0]) for i, n in enumerate(names)}
        for k, v in fixed.items():
            th[k] = np.full(int(V["nset"]), float(v))
        days, T, R, sw, w, ws = forcing(c)
        yrs = S[(S.code == c) & (S.split == "train")].year.tolist()
        if C.get("train_frac"):                       # E6 (identifiability): nested random subset of the train years, same order per glacier
            order = np.random.default_rng(int(C.get("train_subset_seed", _seeds()["train_subset"]))).permutation(sorted(yrs))
            yrs = sorted(int(y) for y in order[:max(2, int(np.ceil(float(C["train_frac"]) * len(yrs))))])
        yv_ = S[(S.code == c) & (S.split == "val")].year.tolist()
        a0, w0 = rates(days, simulate(days, T, R, sw, w, th), yrs + yv_, ws)
        a2, w2 = rates(days, simulate(days, T + 2.0, R, sw, w, th), yrs + yv_, ws)
        teachers = []
        for m, g in EC[EC.code == c].groupby("member"):
            d = CT[(CT.code == c) & (CT.member == m)]
            teachers.append(("COSIPY", int(m), g.set_index("year").MB_sim, float(d.d.iloc[0]) if len(d) else np.nan))
        for _, q in EQ[EQ.code == c].iterrows():
            teachers.append(("TropSEB", int(q.member), AN[(AN.code == c) & (AN.member == q.member)].set_index("year").MB_model, float(q.dSMB_T2_glacierwide)))
        for tn, m, tb, dt in teachers:
            yv = np.array([tb.get(y, np.nan) for y in yrs])
            ok = np.isfinite(yv) & np.array([y in a0 for y in yrs])
            if ok.sum() < 2:
                continue
            sim = np.array([a0[y] for y, o in zip(yrs, ok) if o])
            rm = np.sqrt(np.mean((sim - yv[ok][:, None]) ** 2, 0))
            j = int(np.argmin(rm))
            vvals = np.array([tb.get(y, np.nan) for y in yv_])
            okv = np.isfinite(vvals) & np.array([y in a0 for y in yv_], bool) if len(yv_) else np.array([], bool)
            rv = float(np.sqrt(np.mean((np.array([a0[y][j] for y, o in zip(yv_, okv) if o]) - vvals[okv]) ** 2))) if okv.any() else np.nan
            edge = [n for n in names if min(th[n][j] - free[n][0], free[n][1] - th[n][j]) < 0.02 * (free[n][1] - free[n][0])]
            allrows.append(dict(variant=vname, code=c, teacher=tn, member=m, n_train_years=int(ok.sum()), n_val_years=int(okv.sum()) if len(yv_) else 0,
                                dSMB_teacher=dt, dSMB_student=float(w2[j] - w0[j]), RMSE_train=float(rm[j]), RMSE_val=rv, n_free=len(names),
                                edge=bool(edge), edge_detail=" ".join(edge), **{f"p_{n}": float(th[n][j]) for n in th}))
        print(vname, c, "done", flush=True)
Rr = pd.DataFrame(allrows)
Rr["ratio"] = Rr.dSMB_student / Rr.dSMB_teacher
Rr["relerr"] = (Rr.dSMB_student - Rr.dSMB_teacher).abs() / Rr.dSMB_teacher.abs()
Rr.to_csv(OUT / "student_oerlemans_dSMB.csv", index=False)
Sm = Rr.groupby(["variant", "code", "teacher"]).agg(n=("member", "size"), pct_edge=("edge", lambda x: 100 * x.mean()), ratio_median=("ratio", "median"),
                                                     ratio_p10=("ratio", lambda x: x.quantile(0.1)), ratio_p90=("ratio", lambda x: x.quantile(0.9)),
                                                     relerr_median=("relerr", "median"), RMSE_train_median=("RMSE_train", "median"),
                                                     RMSE_val_median=("RMSE_val", "median")).reset_index()
Sm["pass_20pct"] = Sm.relerr_median < 0.2
Sm.to_csv(OUT / "student_oerlemans_summary.csv", index=False)
pd.set_option("display.width", 250)
print(Sm.round(2).to_string(index=False))
print(Sm.groupby(["variant", "teacher"]).pass_20pct.sum())
