"""[COPY forcingnet_v8c.py (10-dic): forcingnet_v8b.py unchanged except that it ALSO saves the trained weights of every glacier x seed
(<FN_OUT>/weights/<CODE>_seed<s>.pt: state_dict, best epoch; any input scaling is rebuilt by this script from the train data). Same seeds and threads (configs/determinism.yaml).]
v8b (DASC report, curves): copy of forcingnet_v8.py that also writes the per-epoch history (train loss = mean of the batch losses,
val loss = loss on the val hours used for early stopping) to <FN_OUT>/<CODE>_hist.csv. Everything else identical.
ForcingNet under warming (question C, Gianella 10-dic; design and prediction written beforehand in REPORTE_SEB.md).
Architecture copied from the course model (${home}/glacier_kd/src/glacierkd/student.py, read only): LSTM 1 layer x 32 on 11 hourly features from T
and P only, heads for RH, U, SW down (Bristow-Campbell tau x factor x TOA) and LW down (emissivity x sigma T^4). Trained per glacier on the AWS
forcing of v8 (measured hours of each variable), train / val split of v8, early stopping on val; input series ends on the last val day.
+2 K: T + 2 in the input; compared with the D1 perturbation (RH constant, SW unchanged, LW by the clear-sky emissivity ratio).
Usage: python forcingnet_v8.py CODE [seeds comma list] [max_epochs] -> forcingnet/<CODE>_seed<s>_monthly.csv, <CODE>_seed<s>_summary.json"""
from p2paths import GIA, V8DIR  # noqa: F401  (configs/paths.yaml)
import sys as _sys
_sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from p2config import seeds as _seeds, set_determinism, write_run_info  # noqa: E402  (configs/seeds.yaml; torch determinism; device log)
import json
import math
import os
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

CODE = sys.argv[1]
SEEDS = [int(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else _seeds()["forcingnet"]
MAXEP = int(sys.argv[3]) if len(sys.argv) > 3 else 300     # 40 in the written design; raised (operational) because SG hit 40 still improving
PAT, WIN, BURN, BS, LR = 6, 720, 168, 32, 1e-3
OUT = Path(os.environ.get("FN_OUT", GIA + "/model_v8_dev/m2/seb/forcingnet"))
OUT.mkdir(parents=True, exist_ok=True)
write_run_info(OUT, f"{CODE}_{SEEDS[0]}-{SEEDS[-1]}", "cuda" if torch.cuda.is_available() else "cpu")
dev = "cuda" if torch.cuda.is_available() else "cpu"
set_determinism(script="forcingnet_v8c")
TZ = {"ZON": -4, "AG": -5, "SG": -5, "YAN": -5, "QQG": -5, "QIC": -5, "ANT": -5}
SIGMA, T_MELT, EPS_CLEAR = 5.67e-8, 273.15, 0.6
BC_A, BC_B, BC_C = 0.75, 0.01, 2.4
SCALE = {"G": 100.0, "LWin": 30.0, "RH2": 10.0, "U2": 1.5}
F8 = Path(V8DIR) / "data" / "forzante_v8"
SPL = pd.read_csv(F8 / "splits_v8.csv")
at = pd.read_csv(GIA + f"/hru_v1/hru/{CODE}_hru_attributes.csv")
w = at.area_frac.values / at.area_frac.sum()
LAT, LON, Z = float((at.lat * w).sum()), float((at.lon * w).sum()), float((at.elev_mean * w).sum())

f = pd.read_csv(F8 / f"{CODE}_forcing.csv", parse_dates=["time_utc"])
lday = (f.time_utc + pd.Timedelta(hours=TZ[CODE]) - pd.Timedelta(hours=1)).dt.floor("D")
last = pd.Timestamp(SPL[(SPL.code == CODE) & (SPL.split == "val")].end.max())
f, lday = f[lday <= last].reset_index(drop=True), lday[lday <= last].reset_index(drop=True)
lab = pd.Series("other", index=f.index)
for _, r in SPL[(SPL.code == CODE) & SPL.split.isin(["train", "val"])].iterrows():
    lab[(lday >= pd.Timestamp(r.start)) & (lday <= pd.Timestamp(r.end))] = r.split
lab = lab.values
# solar geometry (NOAA), mid-hour of the hour-ending stamp
tm = f.time_utc - pd.Timedelta(minutes=30)
doy = tm.dt.dayofyear.values
hr = tm.dt.hour.values + tm.dt.minute.values / 60.0
g = 2 * np.pi / 365 * (doy - 1 + (hr - 12) / 24)
eqt = 229.18 * (0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g) - 0.014615 * np.cos(2 * g) - 0.040849 * np.sin(2 * g))
decl = 0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g) - 0.006758 * np.cos(2 * g) + 0.000907 * np.sin(2 * g) - 0.002697 * np.cos(3 * g) + 0.00148 * np.sin(3 * g)
ha = np.radians((hr * 60 + eqt + 4 * LON) / 4 - 180)
cosz = np.sin(np.radians(LAT)) * np.sin(decl) + np.cos(np.radians(LAT)) * np.cos(decl) * np.cos(ha)
toa = 1361.0 * (1 + 0.033 * np.cos(2 * np.pi * doy / 365)) * np.clip(cosz, 0, None)
loc = f.time_utc + pd.Timedelta(hours=TZ[CODE])
hloc, dloc = loc.dt.hour.values, loc.dt.dayofyear.values
Tk = f.T2.values.astype(float) + (T_MELT if f.T2.max() < 100 else 0.0)
P = f.RRR.values.astype(float)


def features(Tk):
    s = pd.Series(Tk)
    dtr = (s.rolling(24, min_periods=1).max() - s.rolling(24, min_periods=1).min()).values
    X = np.stack([(Tk - T_MELT) / 10.0, np.log1p(np.clip(P, 0, None)), dtr / 10.0, toa / 1000.0, cosz,
                  np.sin(hloc * 2 * np.pi / 24), np.cos(hloc * 2 * np.pi / 24), np.sin(dloc * 2 * np.pi / 365), np.cos(dloc * 2 * np.pi / 365),
                  np.full_like(Tk, Z / 5000.0), np.full_like(Tk, LAT / 10.0)], 1)
    return torch.tensor(X, dtype=torch.float32), torch.tensor(dtr, dtype=torch.float32)


class ForcingNet(nn.Module):
    def __init__(self, hidden=32):
        super().__init__()
        self.lstm = nn.LSTM(11, hidden, 1, batch_first=True)
        self.head = nn.Linear(hidden, 4)
        nn.init.zeros_(self.head.weight)
        b = torch.tensor([math.log((1 - 0.3) / (2.0 - 1)), 0.0, math.log((70 - 10) / (100 - 70)), math.log((3 - 0.5) / (10 - 3))])
        with torch.no_grad():
            self.head.bias.copy_(b)

    def forward(self, x):
        r = torch.sigmoid(self.head(self.lstm(x)[0]))
        return 0.3 + 1.7 * r[..., 0], r[..., 1], 10 + 90 * r[..., 2], 0.5 + 9.5 * r[..., 3]


def physical(o, Tk_t, dtr_t, toa_t):
    f_tau, cloud, RH, U = o
    G = (BC_A * (1 - torch.exp(-BC_B * dtr_t ** BC_C)) * f_tau).clamp(0.02, 0.9) * toa_t
    LW = (EPS_CLEAR + (1 - EPS_CLEAR) * cloud) * SIGMA * Tk_t ** 4
    return {"G": G, "LWin": LW, "RH2": RH, "U2": U}


X0, dtr0 = features(Tk)
X2, dtr2 = features(Tk + 2.0)
Tt0, Tt2, toat = torch.tensor(Tk, dtype=torch.float32), torch.tensor(Tk + 2.0, dtype=torch.float32), torch.tensor(toa, dtype=torch.float32)
tgt, msk = {}, {}
for v in SCALE:
    col = "SWin" if v == "G" and "SWin" in f else v
    y = f[col].values.astype(float) if col in f else np.full(len(f), np.nan)
    m = (f[f"src_{v}"].values == 0) & np.isfinite(y)
    tgt[v], msk[v] = torch.tensor(np.nan_to_num(y), dtype=torch.float32), torch.tensor(m)
N = len(f)
starts = np.arange(0, N - BURN, WIN)
trw = [s for s in starts if (lab[max(0, s):s + WIN + BURN] == "train").any()]
tr_mask, va_mask = torch.tensor(lab == "train"), torch.tensor(lab == "val")


def loss_on(out, sl, which):
    tot, n = 0.0, 0
    for v in SCALE:
        k = msk[v][sl] & which[sl]
        if k.any():
            tot = tot + torch.mean(((out[v][k] - tgt[v][sl][k]) / SCALE[v]) ** 2)
            n += 1
    return tot / max(n, 1)


def full_pass(net, X, dtr, Tt, chunk=8760):
    """whole series in chunks with the LSTM state carried over (cuDNN does not support one 1e5-step sequence)."""
    outs, hc = [], None
    with torch.no_grad():
        for a in range(0, len(X), chunk):
            y, hc = net.lstm(X[a:a + chunk][None].contiguous().to(dev), hc)
            outs.append(torch.sigmoid(net.head(y))[0].cpu())
    r = torch.cat(outs)
    o = (0.3 + 1.7 * r[:, 0], r[:, 1], 10 + 90 * r[:, 2], 0.5 + 9.5 * r[:, 3])
    return physical(o, Tt, dtr, toat)


def esat(Tk):
    Tc = Tk - 273.15
    return 6.112 * np.exp(17.62 * Tc / (243.12 + Tc))


def eps_cs(Tk, RH):
    e = RH / 100.0 * esat(Tk)
    return 0.23 + 0.433 * (100 * e / Tk) ** (1 / 8)


mon = loc.dt.month.values
keep = np.isin(lab, ["train", "val"])
for seed in SEEDS:
    t0 = time.time()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = ForcingNet().to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    best, best_ep, state, bad = np.inf, -1, None, 0
    hist = []
    for ep in range(MAXEP):
        net.train()
        bls = []
        perm = rng.permutation(len(trw))
        for a in range(0, len(perm), BS):
            idx = [trw[i] for i in perm[a:a + BS]]
            L = min(WIN + BURN, min(N - s for s in idx))
            xb = torch.stack([X0[s:s + L] for s in idx]).to(dev)
            o = net(xb)
            loss, cnt = 0.0, 0
            for j, s in enumerate(idx):
                sl = slice(s + BURN, s + L)
                oj = physical(tuple(x[j, BURN:] for x in o), Tt0[sl].to(dev), dtr0[sl].to(dev), toat[sl].to(dev))
                for v in SCALE:
                    k = (msk[v][sl] & tr_mask[sl]).to(dev)
                    if k.any():
                        loss = loss + torch.mean(((oj[v][k] - tgt[v][sl].to(dev)[k]) / SCALE[v]) ** 2)
                        cnt += 1
            if cnt == 0:
                continue
            opt.zero_grad()
            (loss / cnt).backward()
            opt.step()
            bls.append(float(loss / cnt))
        net.eval()
        out = full_pass(net, X0, dtr0, Tt0)
        vl = float(loss_on(out, slice(0, N), va_mask))
        hist.append(dict(model="ForcingNet", code=CODE, member="station forcing", seed=seed, epoch=ep + 1, loss_train=float(np.mean(bls)) if bls else np.nan,
                         loss_stop=vl, loss_val=vl))
        if vl < best - 1e-6:
            best, best_ep, bad = vl, ep, 0
            state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= PAT:
                break
    H = pd.DataFrame(hist)
    H["best_epoch"] = best_ep + 1
    hp = OUT / f"{CODE}_hist.csv"
    H.to_csv(hp, mode="a", header=not hp.exists(), index=False)
    net.load_state_dict(state)
    net.eval()
    (OUT / "weights").mkdir(exist_ok=True)
    torch.save(dict(state_dict=state, code=CODE, seed=seed, best_epoch=best_ep + 1, epochs_run=ep + 1), OUT / "weights" / f"{CODE}_seed{seed}.pt")
    c, h = full_pass(net, X0, dtr0, Tt0), full_pass(net, X2, dtr2, Tt2)
    RHc, LWc = c["RH2"].numpy(), c["LWin"].numpy()
    ratio = eps_cs(Tk + 2, RHc) * (Tk + 2) ** 4 / (eps_cs(Tk, RHc) * Tk ** 4)
    D = pd.DataFrame(dict(month=mon, dRH=(h["RH2"] - c["RH2"]).numpy(), dSW=(h["G"] - c["G"]).numpy(), dLW=(h["LWin"] - c["LWin"]).numpy(),
                          dU=(h["U2"] - c["U2"]).numpy(), dLW_D1=LWc * (ratio - 1), RH_ctrl=RHc, SW_ctrl=c["G"].numpy(), LW_ctrl=LWc))[keep]
    Mo = D.groupby("month").mean()
    Mo.loc[0] = D.drop(columns="month").mean()          # month 0 = annual (train + val hours)
    Mo = Mo.reset_index().assign(code=CODE, seed=seed)
    Mo.to_csv(OUT / f"{CODE}_seed{seed}_monthly.csv", index=False)
    vfit = {v: float(np.sqrt(np.mean((c[v].numpy()[(msk[v] & va_mask).numpy()] - tgt[v].numpy()[(msk[v] & va_mask).numpy()]) ** 2)))
            if (msk[v] & va_mask).any() else None for v in SCALE}
    json.dump(dict(code=CODE, seed=seed, best_epoch=best_ep + 1, epochs_run=ep + 1, val_loss=best, val_RMSE=vfit, seconds=time.time() - t0, device=dev,
                   n_train_windows=len(trw)), open(OUT / f"{CODE}_seed{seed}_summary.json", "w"))
    a = Mo[Mo.month == 0].iloc[0]
    print(f"{CODE} seed {seed}: ep {ep + 1} best {best_ep + 1} val {best:.3f}; annual dRH {a.dRH:+.2f} dSW {a.dSW:+.2f} dLW {a.dLW:+.2f} (D1 {a.dLW_D1:+.2f}) "
          f"[{time.time() - t0:.0f} s, {dev}]", flush=True)
