"""Harmonized teacher dSMB(+2 K) (Gianella 10-dic, checks before new simulations). The COSIPY teacher's dSMB used so far (column d of
benchmark_v8/results/cosipy_hru_T2_members_v21.csv) is over its whole v8 window, i.e. it includes the TEST period and its own aggregation, while
every student's dSMB is from the v8 window start (spin-up excluded) to the LAST VAL DAY, , glacier-wide =
area_frac-weighted HRUs, rate = sum x 365.25 / days; days = (t - 1 h).floor of the stored stamps as in the students. Here the teacher is recomputed exactly like the students from its HRU runs
(hru_ext_v1/runs_t2[_v21]/<CODE>/m<M>_control and _T+2, hourly MB per HRU). Writes harmonized/teacher_dSMB_harmonized.csv."""
from p2paths import GIA, V8DIR  # noqa: F401  (configs/paths.yaml)
from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr

O = Path(GIA + "/model_v8_dev/m2/seb/harmonized")
O.mkdir(parents=True, exist_ok=True)
HX = Path(GIA + "/hru_ext_v1")
CT = pd.read_csv(GIA + "/benchmark_v8/results/cosipy_hru_T2_members_v21.csv")
SPL = pd.read_csv(Path(V8DIR) / "data" / "forzante_v8" / "splits_v8.csv")
W = pd.read_csv(Path(V8DIR) / "results" / "v8_forcing_windows.csv").set_index("code")
TZ = {"ZON": -4, "AG": -5, "SG": -5, "YAN": -5, "QQG": -5, "QIC": -5, "ANT": -5}


def daily(c, m, tag, w):
    for rr in ("runs_t2", "runs_t2_v21"):
        f = sorted((HX / rr / c / f"m{m:04d}_{tag}" / "data" / "output").glob("*.nc"))
        if f:
            break
    with xr.open_dataset(f[0]) as ds:
        t = pd.DatetimeIndex(ds.time.values)
        mb = ds.MB.values.reshape(len(t), -1) @ w
    # same day convention as every student: (t - 1 h).floor of the stored time stamps (identical to lupi.py teacher_daily)
    day = (t - pd.Timedelta(hours=1)).floor("D")
    return pd.Series(mb).groupby(day).sum(), str(f[0])


rows = []
for c, g in CT.groupby("code"):
    at = pd.read_csv(GIA + f"/hru_v1/hru/{c}_hru_attributes.csv").sort_values("hru")
    w = at.area_frac.values / at.area_frac.sum()
    last = pd.Timestamp(SPL[(SPL.code == c) & (SPL.split == "val")].end.max())
    ws = (pd.Timestamp(W.loc[c, "window_start"]) + pd.Timedelta(hours=TZ[c])).floor("D")
    we = pd.Timestamp(W.loc[c, "window_end"])
    for m, d_old in zip(g.member.astype(int), g.d):
        s0, f0 = daily(c, m, "control", w)
        s2, f2 = daily(c, m, "T+2", w)
        k = (s0.index >= ws) & (s0.index <= last)
        k2 = (s2.index >= ws) & (s2.index <= last)
        assert k.sum() == k2.sum()
        r0, r2 = s0[k].sum() * 365.25 / k.sum(), s2[k2].sum() * 365.25 / k2.sum()
        kf = (s0.index >= ws) & (s0.index <= we)
        kf2 = (s2.index >= ws) & (s2.index <= we)
        rows.append(dict(code=c, member=m, window_start=str(ws.date()), window_end_harmonized=str(last.date()), n_days=int(k.sum()),
                         SMB_control=r0, SMB_T2=r2, dSMB_teacher_harmonized=r2 - r0, dSMB_teacher_old_d=float(d_old),
                         dSMB_teacher_fullwindow_recomputed=s2[kf2].sum() * 365.25 / kf2.sum() - s0[kf].sum() * 365.25 / kf.sum(),
                         window_end_old=str(we.date())))
    print(c, len(g), flush=True)
R = pd.DataFrame(rows)
R["diff_harmonized_minus_old"] = R.dSMB_teacher_harmonized - R.dSMB_teacher_old_d
R.to_csv(O / "teacher_dSMB_harmonized.csv", index=False)
pd.set_option("display.width", 250)
print(R.groupby("code")[["dSMB_teacher_old_d", "dSMB_teacher_fullwindow_recomputed", "dSMB_teacher_harmonized", "diff_harmonized_minus_old"]].median().round(3).to_string())
print("rank correlation old vs harmonized per glacier:", R.groupby("code").apply(lambda x: x[["dSMB_teacher_old_d", "dSMB_teacher_harmonized"]].corr("spearman").iloc[0, 1]).round(3).to_dict())
