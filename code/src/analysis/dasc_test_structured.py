"""DASC report, P3 (final numbers on TEST, no refit) and P2 (daily series) for the structured students, DD and PDD. Test opened 2026-12-10 16:56:51.
Per glacier (argument CODE): the forcing is NOT truncated (to the end of the HRU forcing); each fitted student is re-simulated with its
already fitted parameters - for the structured students the 10 LHS starts (the per-start fit of every multistart seed) and the best of 10;
DD / PDD with their grid-search parameters (deterministic). Metrics vs the COSIPY teacher member (its HRU control run): on TEST days, daily RMSE
and r; per TEST segment (splits_v8), the annual-equivalent rate (sum x 365.25 / days) -> RMSE and bias over the segments. Vs OBSERVED: the
reference_mb_v8 years with >= 50 % of their days in test (rule fixed before computing), calendar-year rate vs mb_mwe; the teacher also.
P2: for the selected member, daily MB / albedo / cover of Oerlemans main and LUPI L2 (best of 10), control and +2 K; teacher daily MB control and
+2 K, noon albedo and snow cover (as lupi.py). Writes dasc/test_structured_<CODE>.csv, dasc/test_obs_<CODE>.csv, dasc/series_struct_<CODE>.csv."""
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
OUT.mkdir(exist_ok=True)
HRU, HX = Path(GIA + "/hru_v1/hru"), Path(GIA + "/hru_ext_v1")
SPL = pd.read_csv(Path(V8DIR) / "data" / "forzante_v8" / "splits_v8.csv", parse_dates=["start", "end"])
REF = pd.read_csv(Path(V8DIR) / "data" / "reference_mb_v8.csv", parse_dates=["start", "end"])
CT = pd.read_csv(GIA + "/benchmark_v8/results/cosipy_hru_T2_members_v21.csv")
TI = pd.read_csv(O / "p0" / "ti_teacher_dSMB.csv")
TI = TI[(TI.teacher == "COSIPY") & (TI.code == CODE)].set_index("member")
SC = load_yaml(REPO + "/configs/student_oerlemans.yaml")
PH0 = SC["phase"]
SEL = {"ZON": 793, "AG": 113, "SG": 129, "YAN": 35, "QQG": 123, "QIC": 561, "ANT": 795}
SEEDS = _seeds()["structured_starts"]
PN = ["pf", "c0", "c1", "tau", "a_fresh", "d_star", "a_firn", "t_star", "a_ice"]
TZ = {"ZON": -4, "AG": -5, "SG": -5, "YAN": -5, "QQG": -5, "QIC": -5, "ANT": -5}

# ---- full forcing (as student_oerlemans_core.forcing, without the truncation at the last val day)
ds = xr.open_dataset(HRU / f"{CODE}_hru_forcing.nc")
t = pd.DatetimeIndex(ds.time.values)
day = (t - pd.Timedelta(hours=1)).floor("D")
at = pd.read_csv(HRU / f"{CODE}_hru_attributes.csv").sort_values("hru")
g = lambda v: pd.DataFrame(ds[v].values).groupby(day)  # noqa: E731
T = g("T2").mean().values - 273.15
R = g("RRR").sum().values
sw = np.column_stack([pd.Series(so.sw_pot_daily(t, TZ[CODE], float(r.lat), float(r.lon), float(r.slope_mean), float(r.aspect_circmean))).groupby(day).mean().values
                      for _, r in at.iterrows()])
days = pd.DatetimeIndex(g("T2").mean().index)
w = at.area_frac.values / at.area_frac.values.sum()
lab = pd.Series("other", index=days)
for _, r in SPL[SPL.code == CODE].iterrows():
    lab[(days >= r.start) & (days <= r.end)] = r.split
lab = lab.values
segs = [(r.start, r.end) for _, r in SPL[(SPL.code == CODE) & (SPL.split == "test")].iterrows()]
ref = []
for _, r in REF[REF.code == CODE].iterrows():
    ov = sum(max(0, (min(r.end, e) - max(r.start, s)).days) for s, e in segs)
    if ov / (r.end - r.start).days >= 0.5:
        ref.append((int(r.year), r.start, r.end, float(r.mb_mwe)))


def teacher(m, tag="control", extra=False):
    for rr in ("runs_t2", "runs_t2_v21"):
        f = sorted((HX / rr / CODE / f"m{m:04d}_{tag}" / "data" / "output").glob("*.nc"))
        if f:
            break
    with xr.open_dataset(f[0]) as d2:
        tt = pd.DatetimeIndex(d2.time.values)
        dd = (tt - pd.Timedelta(hours=1)).floor("D")
        mb = pd.Series(d2.MB.values.reshape(len(tt), -1) @ w).groupby(dd).sum().reindex(days)
        if not extra:
            return mb.values, None, None
        hr = np.asarray((tt - pd.Timedelta(hours=1)).hour + 1)
        noon = np.isin(hr, [11, 12, 13, 14])
        alb = pd.Series(d2.ALBEDO.values.reshape(len(tt), -1)[noon] @ w).groupby(dd[noon]).mean().reindex(days)
        cov = pd.Series((d2.SNOWHEIGHT.values.reshape(len(tt), -1) > 0.01).astype(float) @ w).groupby(dd).mean().reindex(days)
        return mb.values, alb.values, cov.values


def metrics(pred, y):
    k = (lab == "test") & np.isfinite(y) & np.isfinite(pred)
    d = dict(n_test_days=int(k.sum()))
    if k.sum() > 2:
        d.update(RMSE_test_daily=float(np.sqrt(np.mean((pred[k] - y[k]) ** 2))), r_test_daily=float(np.corrcoef(pred[k], y[k])[0, 1]))
    e = []
    for s, en in segs:
        ks = (days >= s) & (days <= en) & np.isfinite(y)
        if ks.sum():
            e.append(pred[ks].sum() * 365.25 / ks.sum() - y[ks].sum() * 365.25 / ks.sum())
    if e:
        d.update(RMSE_test_rate=float(np.sqrt(np.mean(np.square(e)))), bias_test_rate=float(np.mean(e)), n_test_segments=len(e))
    return d


def obs_err(pred):
    out = []
    for yr, s, en, mbo in ref:
        ks = (days >= s) & (days < en)
        if ks.sum() > 300 and np.isfinite(pred[ks]).all():
            out.append(pred[ks].sum() * 365.25 / ks.sum() - mbo)
    return out


cache = {}


def seed_table(fam, seed):
    d = O if seed == SEEDS[0] else O / "multistart" / f"s{seed}"
    key = (fam.split()[0] if fam.startswith(("Oerlemans", "LUPI")) else "phase", seed)
    if key not in cache:
        if fam.startswith("Oerlemans"):
            cache[key] = pd.read_csv(d / "student" / "student_oerlemans_dSMB.csv")
        elif fam.startswith("LUPI"):
            cache[key] = pd.read_csv(d / "lupi" / "lupi_members.csv")
        else:
            cache[key] = pd.read_csv(O / "lupi_phase" / "lupi_phase_members.csv") if seed == SEEDS[0] else \
                pd.concat([pd.read_csv(f) for f in sorted((d / "lupi_phase").glob("lupi_phase_*.csv"))])
    tb = cache[key]
    tb = tb[(tb.code == CODE)]
    if fam.startswith("Oerlemans"):
        return tb[(tb.teacher == "COSIPY") & (tb.variant == ("main" if "main" in fam else "albedo_free"))]
    if fam.startswith("LUPI"):
        return tb[tb.fit == fam.replace("LUPI ", "")]
    return tb[tb.fit == fam]


FAMS = ["Oerlemans annual (main)", "Oerlemans annual albedo_free", "LUPI L1", "LUPI L2", "LUPI L2_annual", "L2_phaseT", "annual_main_phaseT",
        "L2_phaseT_c1phys", "annual_main_phaseT_c1phys"]
MB10 = pd.read_csv(O / "multistart" / "multistart_members_best.csv")
MB10 = MB10[(MB10.best == "of 10") & (MB10.teacher == "COSIPY") & (MB10.code == CODE)]
rows, orows, series = [], [], {}
members = CT[CT.code == CODE].member.astype(int).tolist()
for m in members:
    sel = m == SEL[CODE]
    y, ya, yc = teacher(m, "control", extra=sel)
    oe = obs_err(y)
    orows.append(dict(code=CODE, model="COSIPY teacher", member=m, n_obs_years=len(oe), RMSE_obs=float(np.sqrt(np.mean(np.square(oe)))) if oe else np.nan,
                      bias_obs=float(np.mean(oe)) if oe else np.nan))
    if sel:
        y2, _, _ = teacher(m, "T+2")
        series.update(teacher_mb_control=y, teacher_mb_T2=y2, teacher_albedo_noon=ya, teacher_cover=yc)
    for fam in FAMS:
        prs = []
        for s in SEEDS:
            tb = seed_table(fam, s)
            r = tb[tb.member == m]
            if len(r):
                prs.append((s, r.iloc[0]))
        if not prs:
            continue
        th = {k: np.array([float(r[f"p_{k}"]) for _, r in prs]) for k in PN}
        r0 = prs[0][1]
        so.FIX = {"T50_T2": float(r0.cosipy_center) + 0.01, "T50_T2_scale": 1.0 / (2.0 * float(r0.cosipy_spread))} if "phaseT" in fam else PH0
        mb, alb, cov = so.simulate_full(days, T, R, sw, w, th, 0.003)
        best_seed = int(MB10[(MB10.family == fam) & (MB10.member == m)].seed.iloc[0]) if ((MB10.family == fam) & (MB10.member == m)).any() else None
        for j, (s, _) in enumerate(prs):
            d = dict(code=CODE, member=m, family=fam, seed=s, is_best_of_10=(s == best_seed), **metrics(mb[:, j], y))
            oe = obs_err(mb[:, j])
            d.update(n_obs_years=len(oe), RMSE_obs=float(np.sqrt(np.mean(np.square(oe)))) if oe else np.nan, bias_obs=float(np.mean(oe)) if oe else np.nan)
            rows.append(d)
        if sel and fam in ("Oerlemans annual (main)", "LUPI L2") and best_seed is not None:
            j = [s for s, _ in prs].index(best_seed)
            mb2, alb2, cov2 = so.simulate_full(days, T + 2.0, R, sw, w, {k: v[j:j + 1] for k, v in th.items()}, 0.003)
            tag = "oerlemans" if fam.startswith("Oerlemans") else "lupi_L2"
            series.update({f"{tag}_mb_control": mb[:, j], f"{tag}_mb_T2": mb2[:, 0], f"{tag}_albedo_control": alb[:, j], f"{tag}_albedo_T2": alb2[:, 0],
                           f"{tag}_cover_control": cov[:, j], f"{tag}_cover_T2": cov2[:, 0]})
    # DD / PDD
    if m in TI.index:
        q = TI.loc[m]
        acc = (R * np.clip((2 - T) / 2, 0, 1) / 1000.0) @ w
        pdd = (np.maximum(0.0, T) / 1000.0) @ w
        for name, pred in (("DD", q.DD_pf * acc - q.DD_DDF_mm * pdd),):
            d = dict(code=CODE, member=m, family=name, seed=-1, is_best_of_10=True, **metrics(pred, y))
            oe = obs_err(pred)
            d.update(n_obs_years=len(oe), RMSE_obs=float(np.sqrt(np.mean(np.square(oe)))) if oe else np.nan, bias_obs=float(np.mean(oe)) if oe else np.nan)
            rows.append(d)
        ds_, di_, k_ = q.PDD_ds_mm / 1000.0, q.PDD_di_mm / 1000.0, q.PDD_k
        Sn = np.zeros(T.shape[1])
        pr = np.zeros(len(days))
        for i in range(len(days)):
            tt_ = T[i]
            cold = tt_ <= 0
            a_ = np.where(cold, k_ * R[i] / 1000.0, 0.0)
            Sn += a_
            pot = np.where(~cold, ds_ * tt_, 0.0)
            ms = np.minimum(Sn, pot)
            fr = np.where(pot > 0, 1 - ms / np.where(pot > 0, pot, 1), 0.0)
            mi = fr * np.where(~cold, di_ * tt_, 0.0)
            Sn -= ms
            pr[i] = (a_ - ms - mi) @ w
        d = dict(code=CODE, member=m, family="PDD", seed=-1, is_best_of_10=True, **metrics(pr, y))
        oe = obs_err(pr)
        d.update(n_obs_years=len(oe), RMSE_obs=float(np.sqrt(np.mean(np.square(oe)))) if oe else np.nan, bias_obs=float(np.mean(oe)) if oe else np.nan)
        rows.append(d)
    print(CODE, m, flush=True)
pd.DataFrame(rows).to_csv(OUT / f"test_structured_{CODE}.csv", index=False)
pd.DataFrame(orows).to_csv(OUT / f"test_obs_teacher_{CODE}.csv", index=False)
if series:
    S = pd.DataFrame(series, index=days)
    S.insert(0, "split", lab)
    S.insert(0, "member", SEL[CODE])
    S.to_csv(OUT / f"series_struct_{CODE}.csv", index_label="date")
print("done", CODE, "obs test years:", [r[0] for r in ref])
