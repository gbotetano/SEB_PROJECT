"""SEB_PROJECT, pure-ML student (black box with known truth; Gianella 10-dic; design and prediction written beforehand in REPORTE_SEB.md).
Teacher: one accepted COSIPY member (daily glacier-wide control MB). Inputs: ONLY glacier-wide daily T and P (main) or + sin/cos day of year (doy).
ML1 = LSTM (1 layer, 32 units, 365-day sequence ending on the target day); ML2 = dense net with Bolibar-type features (T, P of the day,
T means and P sums over 7, 30, 90 days). Train days = train split, early stopping on the teacher's val days. +2 K = T + 2 on the same series.
3 seeds (20261210 + s). Usage: python ml_student.py CODE MEMBER MODEL VARIANT [max_epochs]  -> ml_student/rows/<CODE>_m<M>_<MODEL>_<VARIANT>.csv"""
from p2paths import GIA, V8DIR, REPO  # noqa: F401  (configs/paths.yaml)
import sys as _sys
_sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from p2config import seeds as _seeds, set_determinism, write_run_info  # noqa: E402  (configs/seeds.yaml; torch determinism; device log)
import sys
import time
import os
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import xarray as xr

set_determinism(script="ml_student")
CODE, MEM, MODEL, VAR = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
MAXEP = int(sys.argv[5]) if len(sys.argv) > 5 else (60 if MODEL == "ML1" else 300)
PAT = 8 if MODEL == "ML1" else 20
BS = 128 if MODEL == "ML1" else 256
SEEDS = [int(x) for x in os.environ["ML_SEEDS"].split(",")] if os.environ.get("ML_SEEDS") else _seeds()["ml_student_default"]
TAG = os.environ.get("ML_TAG", "")
import os
OUT = Path(os.environ.get("ML_OUT", GIA + "/model_v8_dev/m2/seb/ml_student"))
(OUT / "rows").mkdir(parents=True, exist_ok=True)
B = Path(GIA + "/benchmark_v8/results")
V8 = Path(V8DIR)
HX = Path(GIA + "/hru_ext_v1")
HRU = Path(GIA + "/hru_v1/hru")
TZ = {"ZON": -4, "AG": -5, "SG": -5, "YAN": -5, "QQG": -5, "QIC": -5, "ANT": -5}
SPL = pd.read_csv(V8 / "data" / "forzante_v8" / "splits_v8.csv")
S = pd.read_csv(B / "annual_splits.csv")
W = pd.read_csv(V8 / "results" / "v8_forcing_windows.csv").set_index("code")
EC = pd.read_csv(B / "ec_annual_members_cosipy_v21.csv")
CT = pd.read_csv(B / "cosipy_hru_T2_members_v21.csv")
t0 = time.time()
# ---- forcing (as ti_teacher.py): local days, daily mean T and daily P sum per HRU, glacier-wide = area-weighted
ds = xr.open_dataset(HRU / f"{CODE}_hru_forcing.nc")
t = pd.DatetimeIndex(ds.time.values)
day = (t - pd.Timedelta(hours=1)).floor("D")
last = pd.Timestamp(SPL[(SPL.code == CODE) & (SPL.split == "val")].end.max())
k = np.asarray(day <= last)
af = ds["area_frac"].values.astype(float)
w = af / af.sum()
T = (pd.DataFrame(ds["T2"].values[k] - 273.15).groupby(day[k]).mean().values @ w)
P = (pd.DataFrame(ds["RRR"].values[k]).groupby(day[k]).sum().values @ w)
days = pd.DatetimeIndex(pd.DataFrame(index=day[k]).groupby(level=0).size().index)
ws = (pd.Timestamp(W.loc[CODE, "window_start"]) + pd.Timedelta(hours=TZ[CODE])).floor("D")
# ---- teacher daily MB (as lupi.py)
f = sorted((HX / "runs_t2" / CODE / f"m{MEM:04d}_control" / "data" / "output").glob("*.nc")) or \
    sorted((HX / "runs_t2_v21" / CODE / f"m{MEM:04d}_control" / "data" / "output").glob("*.nc"))
dt_ = xr.open_dataset(f[0])
at = pd.read_csv(HRU / f"{CODE}_hru_attributes.csv").sort_values("hru")
wt = at.area_frac.values / at.area_frac.values.sum()
tt = pd.DatetimeIndex(dt_.time.values)
dd = (tt - pd.Timedelta(hours=1)).floor("D")
kk = np.asarray(dd <= last)
mb = pd.Series(dt_.MB.values.reshape(len(tt), -1)[kk] @ wt).groupby(dd[kk]).sum().reindex(days)
y = mb.values
lab = pd.Series("other", index=days)
for _, r in SPL[(SPL.code == CODE) & SPL.split.isin(["train", "val"])].iterrows():
    lab[(days >= pd.Timestamp(r.start)) & (days <= pd.Timestamp(r.end))] = r.split
lab = lab.values
tr = (lab == "train") & np.isfinite(y)
va = (lab == "val") & np.isfinite(y)
STOP = os.environ.get("ML_STOP", "val")              # "val" (original; leaks into the val metrics) or "train15" (Gianella 10-dic, rigor)
if STOP == "train15":
    tyrs = sorted(set(days[tr].year))
    nst = max(1, int(np.ceil(0.15 * len(tyrs))))
    st_ = tr & np.isin(days.year, tyrs[-nst:])
    tr = tr & ~st_
else:
    st_ = va
Tmax_train = float(T[tr].max())


def feats(Tser):
    if MODEL == "ML1":
        X = [Tser, P]
    else:
        st, sp = pd.Series(Tser), pd.Series(P)
        X = [Tser, P] + [st.rolling(n, min_periods=1).mean().values for n in (7, 30, 90)] + [sp.rolling(n, min_periods=1).sum().values for n in (7, 30, 90)]
    if VAR == "doy":
        X += [np.sin(2 * np.pi * days.dayofyear / 365.25), np.cos(2 * np.pi * days.dayofyear / 365.25)]
    return np.stack(X, 1).astype(np.float32)


X0 = feats(T)
X2 = feats(T + 2.0)
mu, sd = X0[tr].mean(0), X0[tr].std(0) + 1e-6
X0n, X2n = (X0 - mu) / sd, (X2 - mu) / sd
ym, ys = y[tr].mean(), y[tr].std()
yn = ((y - ym) / ys).astype(np.float32)
L = 365


def windows(Xn):
    Xp = np.concatenate([np.zeros((L - 1, Xn.shape[1]), np.float32), Xn])
    return torch.from_numpy(Xp)


class LSTM(torch.nn.Module):
    def __init__(s, nf):
        super().__init__()
        s.l = torch.nn.LSTM(nf, 32, 1, batch_first=True)
        s.o = torch.nn.Linear(32, 1)

    def forward(s, x):
        return s.o(s.l(x)[0][:, -1]).squeeze(-1)


def net(nf):
    if MODEL == "ML1":
        return LSTM(nf)
    return torch.nn.Sequential(torch.nn.Linear(nf, 32), torch.nn.ReLU(), torch.nn.Linear(32, 32), torch.nn.ReLU(), torch.nn.Linear(32, 1), torch.nn.Flatten(0))


def batch(Xt, idx):
    if MODEL == "ML1":
        return torch.stack([Xt[i:i + L] for i in idx])        # padded index i -> days i-364..i
    return Xt[idx]


def predict(m, Xt, idx):
    out = []
    with torch.no_grad():
        for a in range(0, len(idx), 1024):
            out.append(m(batch(Xt, idx[a:a + 1024])))
    return torch.cat(out).numpy() * ys + ym


X0t = windows(X0n) if MODEL == "ML1" else torch.from_numpy(X0n)
X2t = windows(X2n) if MODEL == "ML1" else torch.from_numpy(X2n)
itr, iva, ist = np.where(tr)[0], np.where(va)[0], np.where(st_)[0]
yt = torch.from_numpy(yn)
inw = np.asarray(days >= ws)
iall = np.arange(len(days))
yrs_v = S[(S.code == CODE) & (S.split == "val")].year.tolist()
tb = EC[(EC.code == CODE) & (EC.member == MEM)].set_index("year").MB_sim
dteach = float(CT[(CT.code == CODE) & (CT.member == MEM)].d.iloc[0])
rows = []
for seed in SEEDS:
    ts = time.time()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    m = net(X0n.shape[1])
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    best, best_ep, best_state, bad, ep = np.inf, -1, None, 0, 0
    for ep in range(MAXEP):
        m.train()
        perm = rng.permutation(itr)
        for a in range(0, len(perm), BS):
            idx = perm[a:a + BS]
            opt.zero_grad()
            loss = torch.mean((m(batch(X0t, idx)) - yt[idx]) ** 2)
            loss.backward()
            opt.step()
        m.eval()
        vl = float(np.mean((predict(m, X0t, ist) - y[ist]) ** 2) / ys ** 2)
        if not np.isfinite(vl):
            break
        if vl < best - 1e-6:
            best, best_ep, bad = vl, ep, 0
            best_state = {k_: v.clone() for k_, v in m.state_dict().items()}
        else:
            bad += 1
            if bad >= PAT:
                break
    m.load_state_dict(best_state)
    m.eval()
    p0, p2 = predict(m, X0t, iall), predict(m, X2t, iall)
    r0 = p0[inw].sum() * 365.25 / inw.sum()
    r2 = p2[inw].sum() * 365.25 / inw.sum()
    dml = float(r2 - r0)
    ann = []
    for yy in yrs_v:
        kv = inw & (days.year == yy)
        if kv.sum() and np.isfinite(tb.get(yy, np.nan)):
            ann.append((p0[kv].sum() * 365.25 / kv.sum(), float(tb[yy])))
    ann = np.array(ann) if ann else np.zeros((0, 2))
    rows.append(dict(code=CODE, member=MEM, model=MODEL, variant=VAR, seed=seed, epochs_run=ep + 1, best_epoch=best_ep + 1, val_loss_std=best,
                     dSMB_ml=dml, dSMB_teacher=dteach, ratio=dml / dteach, relerr=abs(dml - dteach) / abs(dteach),
                     n_val_years=len(ann), RMSE_val_annual=float(np.sqrt(np.mean((ann[:, 0] - ann[:, 1]) ** 2))) if len(ann) else np.nan,
                     bias_val_annual=float(np.mean(ann[:, 0] - ann[:, 1])) if len(ann) else np.nan,
                     r_val_annual=float(np.corrcoef(ann[:, 0], ann[:, 1])[0, 1]) if len(ann) >= 3 else np.nan,
                     RMSE_val_daily=float(np.sqrt(np.mean((p0[iva] - y[iva]) ** 2))), r_val_daily=float(np.corrcoef(p0[iva], y[iva])[0, 1]),
                     frac_days_T2_above_train_max=float(np.mean((T[inw] + 2.0) > Tmax_train)), n_train_days=int(tr.sum()), n_val_days=int(va.sum()), stop_set=STOP, n_stop_days=int(st_.sum()),
                     sec=time.time() - ts))
    print(f"{CODE} m{MEM} {MODEL} {VAR} seed {seed}: ep {ep + 1} best {best_ep + 1} val {best:.3f} dSMB {dml:.3f} vs teacher {dteach:.3f} ({time.time() - ts:.0f} s)", flush=True)
pd.DataFrame(rows).to_csv(OUT / "rows" / f"{CODE}_m{MEM:04d}_{MODEL}_{VAR}{TAG}.csv", index=False)
print(f"done in {time.time() - t0:.0f} s")
