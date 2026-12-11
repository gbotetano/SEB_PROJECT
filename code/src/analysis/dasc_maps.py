"""DASC M1: distributed maps per HRU (no fitting; already fitted parameters; teacher from its stored HRU runs). Argument: CODE.
Window = the harmonized one of every dSMB in the report: v8 window start (spin-up excluded) .. last VAL day; day = (t - 1 h).floor;
annual mean SMB per HRU = sum over the window x 365.25 / n days (m w.e. a-1), control and +2 K, and their difference.
Models (selected COSIPY member of each glacier, ZON 793, AG 113, SG 129, YAN 35, QQG 123, QIC 561, ANT 795):
 - COSIPY teacher: MB per HRU from its HRU run (hru_ext_v1/runs_t2[_v21]/<CODE>/m<M>_{control,T+2}).
 - DD (grid-search parameters, p0/ti_teacher_dSMB.csv), Oerlemans main and LUPI L2 (best of 10 LHS starts, multistart_members_best.csv):
   re-simulated per HRU with simulate_hru() below = student_oerlemans_core.simulate_full without the area aggregation (same loop, checked:
   the area-weighted sum reproduces simulate_full to 1e-12).
 - TropSEB: the stored HRU outputs keep only the glacier-wide sum (smb_daily_gw), so per-HRU maps need a new run; NOT launched (declared).
 - ML students: glacier-wide (glacier-wide T and P inputs, glacier-wide target): no per-HRU map exists (declared).
Also: cell -> HRU assignment (50 m cells of the static file, MASK == 1; same HRU rule as hru_v1/build/H1_inputs_hru_cells.py, checked against
the n_cells of the attributes) and the glacier contour = edges of the model mask cells (lon/lat segments).
Writes dasc/M1_hru_smb_<CODE>.csv, dasc/M1_cells_<CODE>.csv, dasc/M1_outline_mask_<CODE>.csv, dasc/M1_check_<CODE>.csv."""
from p2paths import GIA, V8DIR, REPO  # noqa: F401  (configs/paths.yaml)
import sys as _sys
_sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from p2config import seeds as _seeds  # noqa: E402  (configs/seeds.yaml)
from p2config import load_yaml  # noqa: E402  (placeholders of configs/ expanded from configs/paths.yaml)
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import student_oerlemans_core as so  # noqa: E402

CODE = sys.argv[1]
O = Path(GIA + "/model_v8_dev/m2/seb")
OUT = O / "dasc"
HRU, HX = Path(GIA + "/hru_v1/hru"), Path(GIA + "/hru_ext_v1")
V8H = Path.home() / "cosipy_hpc_v8"
SPL = pd.read_csv(Path(V8DIR) / "data" / "forzante_v8" / "splits_v8.csv", parse_dates=["start", "end"])
W = pd.read_csv(Path(V8DIR) / "results" / "v8_forcing_windows.csv").set_index("code")
S8 = pd.read_csv(V8H / "data" / "extras_v8" / "extras_v8" / "sites_v8.csv").set_index("code")
TI = pd.read_csv(O / "p0" / "ti_teacher_dSMB.csv")
TI = TI[(TI.teacher == "COSIPY") & (TI.code == CODE)].set_index("member")
SC = load_yaml(REPO + "/configs/student_oerlemans.yaml")
SEL = {"ZON": 793, "AG": 113, "SG": 129, "YAN": 35, "QQG": 123, "QIC": 561, "ANT": 795}
PN = ["pf", "c0", "c1", "tau", "a_fresh", "d_star", "a_firn", "t_star", "a_ice"]
TZ = {"ZON": -4, "AG": -5, "SG": -5, "YAN": -5, "QQG": -5, "QIC": -5, "ANT": -5}
M = SEL[CODE]
at = pd.read_csv(HRU / f"{CODE}_hru_attributes.csv").sort_values("hru").reset_index(drop=True)
# ---------------- cell -> HRU and contour
st = xr.open_dataset(V8H / "data" / "static" / S8.loc[CODE, "static_file"])
mk = st.MASK.values == 1
z, asp, sl = st.HGT.values, st.ASPECT.values, st.SLOPE.values
lat2, lon2 = np.meshgrid(st.lat.values, st.lon.values, indexing="ij")
band = (np.floor(z / 50.0) * 50).astype(int)
acl = np.select([(asp >= 315) | (asp < 45), asp < 135, asp < 225], ["N", "E", "S"], "W")
key = np.where(mk, np.char.add(np.char.add(band.astype(str), "_"), acl), "")
kid = dict(zip(at.hru_key, at.hru))
ii, jj = np.nonzero(mk)
cells = pd.DataFrame(dict(code=CODE, i_lat=ii, j_lon=jj, lon=lon2[ii, jj], lat=lat2[ii, jj], z=z[ii, jj], slope=sl[ii, jj], aspect=asp[ii, jj],
                          hru_key=key[ii, jj]))
cells["hru_id"] = cells.hru_key.map(kid).astype(int)
cells = cells.merge(at[["hru", "band_m", "aspect_class"]].rename(columns={"hru": "hru_id"}), on="hru_id")
nc = cells.groupby("hru_id").size().reindex(at.hru).values
assert (nc == at.n_cells.values).all(), "cell count per HRU differs from the attributes"
cells.to_csv(OUT / f"M1_cells_{CODE}.csv", index=False, float_format="%.6f")
la, lo = st.lat.values, st.lon.values
ela = np.r_[la[0] - (la[1] - la[0]) / 2, (la[:-1] + la[1:]) / 2, la[-1] + (la[-1] - la[-2]) / 2]
elo = np.r_[lo[0] - (lo[1] - lo[0]) / 2, (lo[:-1] + lo[1:]) / 2, lo[-1] + (lo[-1] - lo[-2]) / 2]
P = np.pad(mk, 1)
seg = []
for i, j in zip(ii, jj):
    if not P[i, j + 1]:      # lat index - 1 neighbour (row i-1)
        seg.append((elo[j], ela[i], elo[j + 1], ela[i]))
    if not P[i + 2, j + 1]:
        seg.append((elo[j], ela[i + 1], elo[j + 1], ela[i + 1]))
    if not P[i + 1, j]:
        seg.append((elo[j], ela[i], elo[j], ela[i + 1]))
    if not P[i + 1, j + 2]:
        seg.append((elo[j + 1], ela[i], elo[j + 1], ela[i + 1]))
pd.DataFrame(seg, columns=["lon1", "lat1", "lon2", "lat2"]).assign(code=CODE).to_csv(OUT / f"M1_outline_mask_{CODE}.csv", index=False, float_format="%.6f")
# ---------------- forcing (as dasc_test_structured: full HRU forcing) and window
ds = xr.open_dataset(HRU / f"{CODE}_hru_forcing.nc")
t = pd.DatetimeIndex(ds.time.values)
day = (t - pd.Timedelta(hours=1)).floor("D")
g = lambda v: pd.DataFrame(ds[v].values).groupby(day)  # noqa: E731
T = g("T2").mean().values - 273.15
R = g("RRR").sum().values
sw = np.column_stack([pd.Series(so.sw_pot_daily(t, TZ[CODE], float(r.lat), float(r.lon), float(r.slope_mean), float(r.aspect_circmean))).groupby(day).mean().values
                      for _, r in at.iterrows()])
days = pd.DatetimeIndex(g("T2").mean().index)
w = at.area_frac.values / at.area_frac.values.sum()
last = pd.Timestamp(SPL[(SPL.code == CODE) & (SPL.split == "val")].end.max())
ws = (pd.Timestamp(W.loc[CODE, "window_start"]) + pd.Timedelta(hours=TZ[CODE])).floor("D")


def rate(d_index, mb):
    k = np.asarray((d_index >= ws) & (d_index <= last))
    return mb[k].sum(0) * 365.25 / k.sum(), int(k.sum())


def simulate_hru(days, T, R, sw, th):
    """student_oerlemans_core.simulate_full for ONE parameter set, returning daily MB per HRU [days, n_hru] (no area aggregation)."""
    fs = 1 / (1 + np.exp((T - so.FIX["T50_T2"]) / so.FIX["T50_T2_scale"]))
    nh = T.shape[1]
    Sn, age = np.zeros(nh), np.full(nh, 30.0)
    out = np.zeros((len(days), nh))
    for i in range(len(days)):
        snow = th["pf"] * R[i] * fs[i] / 1000.0
        Sn += snow
        age = np.where(snow >= 0.001, 0.0, age + 1.0)
        a_s = th["a_firn"] + (th["a_fresh"] - th["a_firn"]) * np.exp(-age / th["t_star"])
        alb = th["a_ice"] + (a_s - th["a_ice"]) * (1 - np.exp(-Sn / th["d_star"]))
        q = (1 - alb) * th["tau"] * sw[i] + th["c0"] + th["c1"] * T[i]
        melt = np.maximum(q, 0.0) * 86400.0 / so.RLF
        Sn -= np.minimum(Sn, melt)
        out[i] = snow - melt
    return out


rows, chk = [], []


def add(model, variant, r0, r2, n):
    for h, a in at.iterrows():
        rows.append(dict(code=CODE, model=model, member=M, variant=variant, hru_id=int(a.hru), hru_key=a.hru_key, band_m=int(a.band_m), aspect_class=a.aspect_class,
                         area_km2=float(a.area_km2), area_frac=float(w[h]), elev_mean=float(a.elev_mean), smb_control=float(r0[h]), smb_T2=float(r2[h]),
                         dsmb_T2=float(r2[h] - r0[h]), window_start=str(ws.date()), window_end=str(last.date()), n_days=n))
    chk.append(dict(code=CODE, model=model, variant=variant, glacierwide_control=float(r0 @ w), glacierwide_T2=float(r2 @ w), dSMB_T2_from_hru=float((r2 - r0) @ w)))


# COSIPY teacher
rr = {}
for tag in ("control", "T+2"):
    for rd in ("runs_t2", "runs_t2_v21"):
        f = sorted((HX / rd / CODE / f"m{M:04d}_{tag}" / "data" / "output").glob("*.nc"))
        if f:
            break
    with xr.open_dataset(f[0]) as d2:
        tt = pd.DatetimeIndex(d2.time.values)
        dd = (tt - pd.Timedelta(hours=1)).floor("D")
        mb = pd.DataFrame(d2.MB.values.reshape(len(tt), -1)).groupby(dd).sum()
    rr[tag] = rate(pd.DatetimeIndex(mb.index), mb.values)
add("COSIPY teacher", "selected member", rr["control"][0], rr["T+2"][0], rr["control"][1])
H = pd.read_csv(O / "harmonized" / "teacher_dSMB_harmonized.csv").set_index(["code", "member"]).dSMB_teacher_harmonized
chk[-1]["dSMB_reference"] = float(H.loc[(CODE, M)])
chk[-1]["reference_file"] = "harmonized/teacher_dSMB_harmonized.csv"
# DD
q = TI.loc[M]
for dT, key_ in ((0.0, "c"), (2.0, "w")):
    acc = R * np.clip((2 - (T + dT)) / 2, 0, 1) / 1000.0
    pdd = np.maximum(0.0, T + dT) / 1000.0
    rr[key_] = rate(days, q.DD_pf * acc - q.DD_DDF_mm * pdd)
add("DD", "grid search", rr["c"][0], rr["w"][0], rr["c"][1])
chk[-1]["dSMB_reference"] = float(q.dSMB_DD)
chk[-1]["reference_file"] = "p0/ti_teacher_dSMB.csv (dSMB_DD; window of that file, may differ from the harmonized one)"
# Oerlemans main and LUPI L2, best of 10
MB10 = pd.read_csv(O / "multistart" / "multistart_members_best.csv")
MB10 = MB10[(MB10.best == "of 10") & (MB10.teacher == "COSIPY") & (MB10.code == CODE) & (MB10.member == M)]
so.FIX = SC["phase"]
for fam in ("Oerlemans annual (main)", "LUPI L2"):
    s = int(MB10[MB10.family == fam].seed.iloc[0])
    d = O if s == _seeds()["structured_starts"][0] else O / "multistart" / f"s{s}"
    if fam.startswith("Oerlemans"):
        tb = pd.read_csv(d / "student" / "student_oerlemans_dSMB.csv")
        r = tb[(tb.code == CODE) & (tb.teacher == "COSIPY") & (tb.variant == "main") & (tb.member == M)].iloc[0]
    else:
        tb = pd.read_csv(d / "lupi" / "lupi_members.csv")
        r = tb[(tb.code == CODE) & (tb.fit == "L2") & (tb.member == M)].iloc[0]
    th = {k: float(r[f"p_{k}"]) for k in PN}
    m0, m2 = simulate_hru(days, T, R, sw, th), simulate_hru(days, T + 2.0, R, sw, th)
    gw, _, _ = so.simulate_full(days, T, R, sw, w, {k: np.array([v]) for k, v in th.items()}, 0.003)
    r0, n = rate(days, m0)
    r2, _ = rate(days, m2)
    add(fam.replace("Oerlemans annual (main)", "Oerlemans main") + " (best of 10)", f"start seed {s}", r0, r2, n)
    chk[-1]["max_abs_diff_vs_simulate_full_daily"] = float(np.abs(m0 @ w - gw[:, 0]).max())
    ref = MB10[MB10.family == fam].iloc[0]
    chk[-1]["dSMB_reference"] = float(ref.dS)
    chk[-1]["reference_file"] = "multistart/multistart_members_best.csv (dS; window of that file, may differ from the harmonized one)"
pd.DataFrame(rows).to_csv(OUT / f"M1_hru_smb_{CODE}.csv", index=False)
C = pd.DataFrame(chk)
C.to_csv(OUT / f"M1_check_{CODE}.csv", index=False)
print(CODE, len(at), "HRUs,", len(cells), "cells,", len(seg), "outline segments")
print(C.round(4).to_string(index=False))
