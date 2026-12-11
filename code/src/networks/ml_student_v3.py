"""v3 (Gianella 10-dic, DASC report; copy of ml_student.py, which is kept unchanged): ML_STOP=train15n = the LAST 15 % of the train days COUNTED
BY NUMBER, with a 14-day gap before (train days in the 14 calendar days before the first stop day are not used); ML_FULL=1 extends the input
series to the end of the test period (training / stop / val masks unchanged; dSMB window unchanged: v8 window start -> last val day) and adds
test metrics vs the teacher; ML_HIST=<file prefix> writes the per-epoch history (train loss = mean of the batch MSE, stop loss, val loss
monitored only); ML_SAVEPRED=1 saves the daily predictions (control and +2 K) of every seed.
SEB_PROJECT, pure-ML student (black box with known truth; Gianella 10-dic; design and prediction written beforehand in REPORTE_SEB.md).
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

set_determinism(script="ml_student_v3")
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
FULL = os.environ.get("ML_FULL") == "1"
endx = pd.Timestamp(SPL[SPL.code == CODE].end.max()) if FULL else last
k = np.asarray(day <= endx)
af = ds["area_frac"].values.astype(float)
w = af / af.sum()
T = (pd.DataFrame(ds["T2"].values[k] - 273.15).groupby(day[k]).mean().values @ w)
P = (pd.DataFrame(ds["RRR"].values[k]).groupby(day[k]).sum().values @ w)
days = pd.DatetimeIndex(pd.DataFrame(index=day[k]).groupby(level=0).size().index)
ws = (pd.Timestamp(W.loc[CODE, "window_start"]) + pd.Timedelta(hours=TZ[CODE])).floor("D")
TEACH = os.environ.get("ML_TEACHER", "cosipy")     # 'tropseb' (Gianella 10-dic, ml_tropseb_teacher): only the target series changes
if TEACH == "tropseb":
    # TropSEB teacher (tropseb/out/benchmark500/equifinality_dSMB_members_main.csv, 22 members): daily glacier-wide SMB of the CONTROL run,
    # hru_B500 for the main members, hru_Afin for the parametric-set members (hru_B500 holds only their +2 K run; hru_Afin is the control
    # export_col.py used for the equifinality dSMB). The npz series covers window start .. last val day (no test).
    TSO = Path(GIA + "/model_v8_dev/m2/tropseb/out")
    EQT = pd.read_csv(TSO / "benchmark500" / "equifinality_dSMB_members_main.csv")
    EQT = EQT[(EQT.code == CODE) & (EQT.member == MEM)].iloc[0]
    for src in ("hru_B500", "hru_Afin"):
        zt = np.load(TSO / src / f"{CODE}.npz")
        jt = [i for i, x in enumerate(zt["cases"]) if int(x[0]) == MEM and x[1] == 0 and x[2] == 0]
        if jt:
            break
    TSRC = src
    mb = pd.Series(zt["smb_daily_gw"][:, jt[0]], index=pd.DatetimeIndex(zt["days"])).reindex(days)
    TMA = pd.read_csv(TSO / "sel500" / "member_annual.csv")
else:
    TSRC = "cosipy hru_ext_v1"
    # ---- teacher daily MB (as lupi.py)
    f = sorted((HX / "runs_t2" / CODE / f"m{MEM:04d}_control" / "data" / "output").glob("*.nc")) or \
        sorted((HX / "runs_t2_v21" / CODE / f"m{MEM:04d}_control" / "data" / "output").glob("*.nc"))
    dt_ = xr.open_dataset(f[0])
    at = pd.read_csv(HRU / f"{CODE}_hru_attributes.csv").sort_values("hru")
    wt = at.area_frac.values / at.area_frac.values.sum()
    tt = pd.DatetimeIndex(dt_.time.values)
    dd = (tt - pd.Timedelta(hours=1)).floor("D")
    kk = np.asarray(dd <= endx)
    mb = pd.Series(dt_.MB.values.reshape(len(tt), -1)[kk] @ wt).groupby(dd[kk]).sum().reindex(days)
y = mb.values
lab = pd.Series("other", index=days)
for _, r in SPL[(SPL.code == CODE) & SPL.split.isin(["train", "val"] + (["test"] if FULL else []))].iterrows():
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
elif STOP == "train15n":
    itr_all = np.nonzero(tr)[0]
    nst = int(np.ceil(0.15 * len(itr_all)))
    st_ = np.zeros(len(tr), bool)
    st_[itr_all[-nst:]] = True
    first_stop = days[itr_all[-nst]]
    gap = np.asarray((days >= first_stop - pd.Timedelta(days=14)) & (days < first_stop))
    tr = tr & ~st_ & ~gap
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
NO_T2 = os.environ.get("ML_NO_T2") == "1"      # p2_final (Gianella 10-dic): no +2 K inference at all
X2 = None if NO_T2 else feats(T + 2.0)
mu, sd = X0[tr].mean(0), X0[tr].std(0) + 1e-6
X0n, X2n = (X0 - mu) / sd, (None if NO_T2 else (X2 - mu) / sd)
ym, ys = y[tr].mean(), y[tr].std()
yn = ((y - ym) / ys).astype(np.float32)
L = int(os.environ.get('ML_SEQ', '365'))           # P6 hyperparameters (defaults = the fixed configuration)
HID, NL = int(os.environ.get('ML_HIDDEN', '32')), int(os.environ.get('ML_LAYERS', '1' if MODEL == 'ML1' else '2'))
DROP, LR, WD = float(os.environ.get('ML_DROPOUT', '0')), float(os.environ.get('ML_LR', '1e-3')), float(os.environ.get('ML_WD', '0'))
DEV = os.environ.get('ML_DEVICE', 'cpu')
write_run_info(OUT, f"{CODE}_m{MEM:04d}_{MODEL}_{VAR}{TAG}_{os.getpid()}", DEV)


def windows(Xn):
    Xp = np.concatenate([np.zeros((L - 1, Xn.shape[1]), np.float32), Xn])
    return torch.from_numpy(Xp)


class LSTM(torch.nn.Module):
    def __init__(s, nf):
        super().__init__()
        s.l = torch.nn.LSTM(nf, HID, NL, batch_first=True, dropout=DROP if NL > 1 else 0.0)
        s.d = torch.nn.Dropout(DROP)
        s.o = torch.nn.Linear(HID, 1)

    def forward(s, x):
        return s.o(s.d(s.l(x)[0][:, -1])).squeeze(-1)


def net(nf):
    if MODEL == "ML1":
        return LSTM(nf)
    layers, k_in = [], nf
    for _ in range(NL):
        layers += [torch.nn.Linear(k_in, HID), torch.nn.ReLU(), torch.nn.Dropout(DROP)]
        k_in = HID
    return torch.nn.Sequential(*layers, torch.nn.Linear(k_in, 1), torch.nn.Flatten(0))


def batch(Xt, idx):
    if MODEL == "ML1":
        return torch.stack([Xt[i:i + L] for i in idx])        # padded index i -> days i-364..i
    return Xt[idx]


def predict(m, Xt, idx):
    out = []
    with torch.no_grad():
        for a in range(0, len(idx), 1024):
            out.append(m(batch(Xt, idx[a:a + 1024]).to(DEV)).cpu())
    return torch.cat(out).numpy() * ys + ym


X0t = windows(X0n) if MODEL == "ML1" else torch.from_numpy(X0n)
X2t = None if NO_T2 else (windows(X2n) if MODEL == "ML1" else torch.from_numpy(X2n))
itr, iva, ist = np.where(tr)[0], np.where(va)[0], np.where(st_)[0]
yt = torch.from_numpy(yn)
inw = np.asarray((days >= ws) & (days <= last))          # dSMB window unchanged (to the last val day)
ite = np.where((lab == "test") & np.isfinite(y))[0] if FULL else np.array([], int)
HIST = os.environ.get("ML_HIST")
hist_rows = []
SAVEP = os.environ.get("ML_SAVEPRED") == "1"
pred_store = {}
iall = np.arange(len(days))
yrs_v = S[(S.code == CODE) & (S.split == "val")].year.tolist()
if TEACH == "tropseb":
    tb = TMA[(TMA.code == CODE) & (TMA.member == MEM)].set_index("year").MB_model        # annual teacher MB (sel500, same runs)
    dteach = float(EQT.dSMB_T2_glacierwide)
else:
    tb = EC[(EC.code == CODE) & (EC.member == MEM)].set_index("year").MB_sim
    dteach = float(CT[(CT.code == CODE) & (CT.member == MEM)].d.iloc[0])
rows = []
for seed in SEEDS:
    ts = time.time()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    m = net(X0n.shape[1])
    m = m.to(DEV)
    opt = torch.optim.Adam(m.parameters(), lr=LR, weight_decay=WD)
    best, best_ep, best_state, bad, ep = np.inf, -1, None, 0, 0
    for ep in range(MAXEP):
        m.train()
        perm = rng.permutation(itr)
        bl = []
        for a in range(0, len(perm), BS):
            idx = perm[a:a + BS]
            opt.zero_grad()
            loss = torch.mean((m(batch(X0t, idx).to(DEV)) - yt[idx].to(DEV)) ** 2)
            loss.backward()
            opt.step()
            bl.append(float(loss) * len(idx))
        m.eval()
        vl = float(np.mean((predict(m, X0t, ist) - y[ist]) ** 2) / ys ** 2)
        if HIST:
            hist_rows.append(dict(model=MODEL, code=CODE, member=MEM, seed=seed, epoch=ep + 1, loss_train=sum(bl) / len(perm), loss_stop=vl,
                                  loss_val=float(np.mean((predict(m, X0t, iva) - y[iva]) ** 2) / ys ** 2)))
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
    if os.environ.get("ML_SAVEWEIGHTS") == "1":                  # code release (10-dic): weights + input / target normalisation of every seed
        (OUT / "weights").mkdir(exist_ok=True)
        torch.save(dict(state_dict=best_state, code=CODE, member=MEM, model=MODEL, variant=VAR, seed=seed, best_epoch=best_ep + 1, epochs_run=ep + 1,
                        x_mean=mu, x_std=sd, y_mean=float(ym), y_std=float(ys), hidden=HID, layers=NL, dropout=DROP, lr=LR, weight_decay=WD, seq=L,
                        teacher=os.environ.get("ML_TEACHER", "cosipy"), stop=STOP), OUT / "weights" / f"{CODE}_m{MEM:04d}_{MODEL}_{VAR}{TAG}_seed{seed}.pt")
    p0 = predict(m, X0t, iall)
    p2 = None if NO_T2 else predict(m, X2t, iall)
    if SAVEP:
        pred_store[seed] = (p0, p2)
    tst = {}
    if len(ite):
        segs = []
        for _, r in SPL[(SPL.code == CODE) & (SPL.split == "test")].iterrows():
            ks = (days >= pd.Timestamp(r.start)) & (days <= pd.Timestamp(r.end)) & np.isfinite(y)
            if ks.sum():
                segs.append((p0[ks].sum() * 365.25 / ks.sum(), y[ks].sum() * 365.25 / ks.sum()))
        segs = np.array(segs)
        tst = dict(RMSE_test_daily=float(np.sqrt(np.mean((p0[ite] - y[ite]) ** 2))), r_test_daily=float(np.corrcoef(p0[ite], y[ite])[0, 1]),
                   n_test_days=len(ite), n_test_segments=len(segs), RMSE_test_annual_rate=float(np.sqrt(np.mean((segs[:, 0] - segs[:, 1]) ** 2))) if len(segs) else np.nan,
                   bias_test_annual_rate=float(np.mean(segs[:, 0] - segs[:, 1])) if len(segs) else np.nan)
    r0 = p0[inw].sum() * 365.25 / inw.sum()
    dml = np.nan if NO_T2 else float(p2[inw].sum() * 365.25 / inw.sum() - r0)
    ann = []
    for yy in yrs_v:
        kv = inw & (days.year == yy)
        if kv.sum() and np.isfinite(tb.get(yy, np.nan)):
            ann.append((p0[kv].sum() * 365.25 / kv.sum(), float(tb[yy])))
    ann = np.array(ann) if ann else np.zeros((0, 2))
    obsx = {}
    if os.environ.get("ML_OBS_EVAL") == "1":                 # p2_final: val annual MB vs OBSERVED (reference_mb_v8, annual_splits val years)
        REFO = pd.read_csv(V8 / "data" / "reference_mb_v8.csv").set_index(["code", "year"]).mb_mwe
        ao = np.array([(p0[inw & (days.year == yy)].sum() * 365.25 / (inw & (days.year == yy)).sum(), float(REFO[(CODE, yy)]))
                       for yy in yrs_v if (CODE, yy) in REFO.index and (inw & (days.year == yy)).sum()]) if len(yrs_v) else np.zeros((0, 2))
        ao = ao if len(ao) else np.zeros((0, 2))
        obsx = dict(n_val_obs_years=len(ao), RMSE_val_obs=float(np.sqrt(np.mean((ao[:, 0] - ao[:, 1]) ** 2))) if len(ao) else np.nan,
                    bias_val_obs=float(np.mean(ao[:, 0] - ao[:, 1])) if len(ao) else np.nan, r_val_obs=float(np.corrcoef(ao[:, 0], ao[:, 1])[0, 1]) if len(ao) >= 3 else np.nan)
    rows.append(dict(code=CODE, member=MEM, model=MODEL, variant=VAR, seed=seed, epochs_run=ep + 1, best_epoch=best_ep + 1, val_loss_std=best,
                     dSMB_ml=dml, dSMB_teacher=dteach, ratio=dml / dteach, relerr=abs(dml - dteach) / abs(dteach),
                     n_val_years=len(ann), RMSE_val_annual=float(np.sqrt(np.mean((ann[:, 0] - ann[:, 1]) ** 2))) if len(ann) else np.nan,
                     bias_val_annual=float(np.mean(ann[:, 0] - ann[:, 1])) if len(ann) else np.nan,
                     r_val_annual=float(np.corrcoef(ann[:, 0], ann[:, 1])[0, 1]) if len(ann) >= 3 else np.nan,
                     RMSE_val_daily=float(np.sqrt(np.mean((p0[iva] - y[iva]) ** 2))), r_val_daily=float(np.corrcoef(p0[iva], y[iva])[0, 1]),
                     frac_days_T2_above_train_max=np.nan if NO_T2 else float(np.mean((T[inw] + 2.0) > Tmax_train)), n_train_days=int(tr.sum()), n_val_days=int(va.sum()), stop_set=STOP, n_stop_days=int(st_.sum()),
                     sec=time.time() - ts, max_epochs=MAXEP, hit_cap=bool(ep + 1 == MAXEP), hidden=HID, layers=NL, dropout=DROP, lr=LR, weight_decay=WD, seq=L if MODEL == "ML1" else np.nan, **tst, **obsx))
    print(f"{CODE} m{MEM} {MODEL} {VAR} seed {seed}: ep {ep + 1} best {best_ep + 1} val {best:.3f} dSMB {dml:.3f} vs teacher {dteach:.3f} ({time.time() - ts:.0f} s)", flush=True)
pd.DataFrame(rows).to_csv(OUT / "rows" / f"{CODE}_m{MEM:04d}_{MODEL}_{VAR}{TAG}.csv", index=False)
if HIST:
    (OUT / "hist").mkdir(exist_ok=True)
    pd.DataFrame(hist_rows).assign(best_epoch=lambda d: d.groupby("seed").loss_stop.transform(lambda x: int(np.argmin(x.values)) + 1)).to_csv(
        OUT / "hist" / f"{CODE}_m{MEM:04d}_{MODEL}_{VAR}{TAG}_hist.csv", index=False)
if SAVEP:
    (OUT / "pred").mkdir(exist_ok=True)
    np.savez_compressed(OUT / "pred" / f"{CODE}_m{MEM:04d}_{MODEL}_{VAR}{TAG}.npz", days=np.array([str(d.date()) for d in days]), split=np.asarray(lab, dtype=str), teacher_control=y,
                        seeds=np.array(sorted(pred_store)), control=np.stack([pred_store[s_][0] for s_ in sorted(pred_store)]),
                        plus2=np.stack([pred_store[s_][1] for s_ in sorted(pred_store)]) if not NO_T2 else np.zeros(0))
print(f"done in {time.time() - t0:.0f} s")
