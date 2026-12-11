"""Functions of the Oerlemans-type student (copied verbatim from student_oerlemans.py, which ran first) plus simulate_full (daily MB, albedo
and snow cover per parameter set), for lupi.py. Set FIX (phase) before use: core.FIX = config['phase']."""
from p2paths import GIA, V8DIR, REPO  # noqa: F401  (configs/paths.yaml)
from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr

V8 = Path(V8DIR)
HRU = Path(GIA + "/hru_v1/hru")
TZ = {"ZON": -4, "AG": -5, "SG": -5, "YAN": -5, "QQG": -5, "QIC": -5, "ANT": -5}
S0, RLF = 1361.0, 1000.0 * 3.34e5
SPL = pd.read_csv(V8 / "data" / "forzante_v8" / "splits_v8.csv")
W = pd.read_csv(V8 / "results" / "v8_forcing_windows.csv").set_index("code")
FIX = None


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


def simulate_full(days, T, R, sw, w, th, cover_swe):
    """as simulate(), also the area-weighted daily albedo and snow cover (area fraction with S > cover_swe m w.e.); each [days, nset]."""
    ns, nh = len(th["pf"]), T.shape[1]
    fs = 1 / (1 + np.exp((T - FIX["T50_T2"]) / FIX["T50_T2_scale"]))
    col = lambda k: th[k][:, None]
    Sn = np.zeros((ns, nh))
    age = np.full((ns, nh), 30.0)
    out, oal, ocv = np.zeros((len(days), ns)), np.zeros((len(days), ns)), np.zeros((len(days), ns))
    for t in range(len(days)):
        snow = col("pf") * R[t][None, :] * fs[t][None, :] / 1000.0
        Sn += snow
        age = np.where(snow >= 0.001, 0.0, age + 1.0)
        a_s = col("a_firn") + (col("a_fresh") - col("a_firn")) * np.exp(-age / col("t_star"))
        alb = col("a_ice") + (a_s - col("a_ice")) * (1 - np.exp(-Sn / col("d_star")))
        q = (1 - alb) * col("tau") * sw[t][None, :] + col("c0") + col("c1") * T[t][None, :]
        melt = np.maximum(q, 0.0) * 86400.0 / RLF
        oal[t] = alb @ w
        Sn -= np.minimum(Sn, melt)
        ocv[t] = (Sn > cover_swe).astype(float) @ w
        out[t] = (snow - melt) @ w
    return out, oal, ocv
