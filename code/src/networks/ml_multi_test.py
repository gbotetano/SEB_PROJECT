"""[COPY ml_multi_test.py, Gianella 10-dic: ml_multi.py with identical training (same config as ml_multi_e200: 10 seeds, max 200 epochs,
patience 5, early stopping on the val days of the training glaciers) that ALSO (1) saves the weights and the normalisation of every fold and
seed (<out>/weights/fold_<CODE>_seed<s>.pt) and (2) evaluates the held-out glacier on its TEST period (test already opened for the v4, not
blind): daily RMSE / r vs the teacher on test days and the annual-equivalent rate per test segment (splits_v8), as ml_student_v3 (P3).
The input and teacher series are extended to the end of test for evaluation only: normalisation, sampling pools (train / val labels) and
the dSMB(+2 K) window (window start .. last val day) are unchanged.]
ML with diversity (space for time; Gianella 10-dic, rule written beforehand in REPORTE_SEB.md). ML1 = LSTM 1 x 32 on 365-day sequences of the
glacier-wide daily T and P plus fixed inputs (glacier attributes from hru_v1; the COSIPY member parameters that vary among the 84 accepted
members, from each member's constants.toml), trained on ALL members of 6 glaciers (leave one glacier out, 7 folds), early stopping on the val
days of the training glaciers; evaluated on the held-out glacier: dSMB(+2 K) ratio per member, share of members with dSMB >= 0, daily val r.
One GPU process. Usage: python ml_multi.py [seeds comma list] [max_epochs] -> ml_multi/fold_<CODE>_seed<s>.csv"""
from p2paths import GIA, V8DIR  # noqa: F401  (configs/paths.yaml)
import sys as _sys
_sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from p2config import seeds as _seeds, set_determinism, write_run_info  # noqa: E402  (configs/seeds.yaml; torch determinism; device log)
import os
import re
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import xarray as xr

SEEDS = [int(x) for x in sys.argv[1].split(",")] if len(sys.argv) > 1 else _seeds()["ml_multi"]
MAXEP = int(sys.argv[2]) if len(sys.argv) > 2 else 25
PAT, BS, NB, L = 5, 1024, 100, 365
OUT = Path(os.environ.get("ML_OUT", GIA + "/model_v8_dev/m2/seb/ml_multi_e200_test"))
OUT.mkdir(parents=True, exist_ok=True)
write_run_info(OUT, f"ml_multi_{SEEDS[0]}-{SEEDS[-1]}", "cuda" if torch.cuda.is_available() else "cpu")
dev = "cuda" if torch.cuda.is_available() else "cpu"
set_determinism(script="ml_multi")
B = Path(GIA + "/benchmark_v8/results")
F8 = Path(V8DIR) / "data" / "forzante_v8"
HX = Path(GIA + "/hru_ext_v1")
TZ = {"ZON": -4, "AG": -5, "SG": -5, "YAN": -5, "QQG": -5, "QIC": -5, "ANT": -5}
CODES = ["ZON", "AG", "SG", "YAN", "QQG", "QIC", "ANT"]
SPL = pd.read_csv(F8 / "splits_v8.csv")
W = pd.read_csv(Path(V8DIR) / "results" / "v8_forcing_windows.csv").set_index("code")
CT = pd.read_csv(B / "cosipy_hru_T2_members_v21.csv")
t0 = time.time()


def run_dir(c, m):
    for rr in ("runs_t2", "runs_t2_v21"):
        p = HX / rr / c / f"m{m:04d}_control"
        if p.exists():
            return p
    raise FileNotFoundError((c, m))


# member parameters (numeric keys that vary among the 84 members)
PR = {}
for c, m in zip(CT.code, CT.member):
    txt = (run_dir(c, int(m)) / "constants.toml").read_text()
    PR[(c, int(m))] = {k: float(v) for k, v in re.findall(r"^(\w+)\s*=\s*([-+0-9.eE]+)\s*(?:#|$)", txt, re.M)}
PD = pd.DataFrame(PR).T
PD = PD.loc[:, PD.std() > 1e-9]
PNAMES = list(PD.columns)
G = {}
for c in CODES:
    ds = xr.open_dataset(GIA + f"/hru_v1/hru/{c}_hru_forcing.nc")
    t = pd.DatetimeIndex(ds.time.values)
    day = (t - pd.Timedelta(hours=1)).floor("D")
    last = pd.Timestamp(SPL[(SPL.code == c) & (SPL.split == "val")].end.max())
    endx = pd.Timestamp(SPL[SPL.code == c].end.max())          # evaluation only (test)
    k = np.asarray(day <= endx)
    at = pd.read_csv(GIA + f"/hru_v1/hru/{c}_hru_attributes.csv").sort_values("hru")
    w = at.area_frac.values / at.area_frac.sum()
    T = pd.DataFrame(ds["T2"].values[k] - 273.15).groupby(day[k]).mean()
    days = pd.DatetimeIndex(T.index)
    T = T.values @ w
    P = pd.DataFrame(ds["RRR"].values[k]).groupby(day[k]).sum().values @ w
    lab = pd.Series("other", index=days)
    for _, r in SPL[(SPL.code == c) & SPL.split.isin(["train", "val", "test"])].iterrows():
        lab[(days >= pd.Timestamp(r.start)) & (days <= pd.Timestamp(r.end))] = r.split
    att = np.array([(at.elev_mean * w).sum(), at.elev_min.min(), at.elev_max.max(), at.area_km2.sum(), (at.lat * w).sum(), (at.slope_mean * w).sum()])
    Y = {}
    for m in CT[CT.code == c].member.astype(int):
        f = sorted((run_dir(c, m) / "data" / "output").glob("*.nc"))[0]
        with xr.open_dataset(f) as d2:
            tt = pd.DatetimeIndex(d2.time.values)
            dd = (tt - pd.Timedelta(hours=1)).floor("D")
            kk = np.asarray(dd <= endx)
            Y[m] = pd.Series(d2.MB.values.reshape(len(tt), -1)[kk] @ w).groupby(dd[kk]).sum().reindex(days).values
    ws = (pd.Timestamp(W.loc[c, "window_start"]) + pd.Timedelta(hours=TZ[c])).floor("D")
    G[c] = dict(days=days, T=T, P=P, lab=lab.values, att=att, Y=Y, inw=np.asarray((days >= ws) & (days <= last)))
    print(f"{c}: {len(days)} days, {len(Y)} members ({time.time() - t0:.0f} s)", flush=True)
print("member parameters used:", PNAMES, flush=True)


class Net(torch.nn.Module):
    def __init__(s, nf):
        super().__init__()
        s.l = torch.nn.LSTM(nf, 32, 1, batch_first=True)
        s.o = torch.nn.Linear(32, 1)

    def forward(s, x):
        return s.o(s.l(x)[0][:, -1]).squeeze(-1)


for out_c in CODES:
    trc = [c for c in CODES if c != out_c]
    Tall = np.concatenate([G[c]["T"][G[c]["lab"] == "train"] for c in trc])
    Pall = np.concatenate([G[c]["P"][G[c]["lab"] == "train"] for c in trc])
    mu, sd = np.array([Tall.mean(), Pall.mean()]), np.array([Tall.std(), Pall.std()])
    A = np.stack([G[c]["att"] for c in trc])
    amu, asd = A.mean(0), A.std(0) + 1e-6
    tr_members = [(c, m) for c in trc for m in G[c]["Y"]]
    pmu, psd = PD.loc[tr_members].mean().values, PD.loc[tr_members].std().values + 1e-9
    Yall = np.concatenate([G[c]["Y"][m][G[c]["lab"] == "train"] for c, m in tr_members])
    ym, ys = np.nanmean(Yall), np.nanstd(Yall)
    XT = {}
    for c in CODES:
        for dT in (0.0, 2.0):
            x = (np.stack([G[c]["T"] + dT, G[c]["P"]], 1) - mu) / sd
            x = np.concatenate([np.zeros((L - 1, 2)), x]).astype(np.float32)
            XT[(c, dT)] = torch.tensor(x, device=dev)
    ST = {(c, m): torch.tensor(np.concatenate([(G[c]["att"] - amu) / asd, (PD.loc[(c, m)].values - pmu) / psd]).astype(np.float32), device=dev)
          for c in CODES for m in G[c]["Y"]}
    NFX = 2 + len(next(iter(ST.values())))

    def windows(c, dT, idx):
        X = XT[(c, dT)]
        ii = torch.as_tensor(idx, device=dev)[:, None] + torch.arange(L, device=dev)[None, :]
        return X[ii]                                                       # [B, L, 2]

    def inputs(c, m, dT, idx):
        w_ = windows(c, dT, idx)
        return torch.cat([w_, ST[(c, m)][None, None, :].expand(len(idx), L, -1)], -1)

    def predict(net, c, m, dT, idx):
        out = []
        with torch.no_grad():
            for a in range(0, len(idx), 4096):
                out.append(net(inputs(c, m, dT, idx[a:a + 4096])).cpu())
        return torch.cat(out).numpy() * ys + ym

    pools = {(c, m): np.where((G[c]["lab"] == "train") & np.isfinite(G[c]["Y"][m]))[0] for c, m in tr_members}
    vpools = {(c, m): np.where((G[c]["lab"] == "val") & np.isfinite(G[c]["Y"][m]))[0] for c, m in tr_members}
    for seed in SEEDS:
        ts = time.time()
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        net = Net(NFX).to(dev)
        opt = torch.optim.Adam(net.parameters(), lr=1e-3)
        best, best_ep, state, bad, ep = np.inf, -1, None, 0, 0
        for ep in range(MAXEP):
            net.train()
            for _ in range(NB):
                c, m = tr_members[rng.integers(len(tr_members))]
                idx = rng.choice(pools[(c, m)], BS)
                y = torch.tensor(((G[c]["Y"][m][idx] - ym) / ys).astype(np.float32), device=dev)
                opt.zero_grad()
                loss = torch.mean((net(inputs(c, m, 0.0, idx)) - y) ** 2)
                loss.backward()
                opt.step()
            net.eval()
            se, n = 0.0, 0
            for (c, m), vi in vpools.items():
                if len(vi):
                    p = predict(net, c, m, 0.0, vi)
                    se += float(np.sum((p - G[c]["Y"][m][vi]) ** 2)) / ys ** 2
                    n += len(vi)
            vl = se / max(n, 1)
            if vl < best - 1e-6:
                best, best_ep, bad = vl, ep, 0
                state = {k_: v.detach().clone() for k_, v in net.state_dict().items()}
            else:
                bad += 1
                if bad >= PAT:
                    break
        net.load_state_dict(state)
        net.eval()
        (OUT / "weights").mkdir(exist_ok=True)
        torch.save(dict(state_dict=state, heldout=out_c, seed=seed, best_epoch=best_ep + 1, epochs_run=ep + 1, L=L, nfx=NFX, mu=mu, sd=sd, amu=amu, asd=asd,
                        pmu=pmu, psd=psd, ym=ym, ys=ys, param_names=PNAMES, train_glaciers=trc), OUT / "weights" / f"fold_{out_c}_seed{seed}.pt")
        g = G[out_c]
        rows = []
        iall = np.arange(len(g["days"]))
        iv = np.where(g["lab"] == "val")[0]
        for m in g["Y"]:
            p0, p2 = predict(net, out_c, m, 0.0, iall), predict(net, out_c, m, 2.0, iall)
            dml = float((p2[g["inw"]].sum() - p0[g["inw"]].sum()) * 365.25 / g["inw"].sum())
            dte = float(CT[(CT.code == out_c) & (CT.member == m)].d.iloc[0])
            yv = g["Y"][m][iv]
            ok = np.isfinite(yv)
            ite = np.where((g["lab"] == "test") & np.isfinite(g["Y"][m]))[0]
            segs = []
            for _, r_ in SPL[(SPL.code == out_c) & (SPL.split == "test")].iterrows():
                ks = (g["days"] >= pd.Timestamp(r_.start)) & (g["days"] <= pd.Timestamp(r_.end)) & np.isfinite(g["Y"][m])
                if ks.sum():
                    segs.append((p0[ks].sum() * 365.25 / ks.sum(), g["Y"][m][ks].sum() * 365.25 / ks.sum()))
            segs = np.array(segs) if segs else np.zeros((0, 2))
            tst = dict(n_test_days=len(ite), RMSE_test_daily=float(np.sqrt(np.mean((p0[ite] - g["Y"][m][ite]) ** 2))) if len(ite) else np.nan,
                       r_test_daily=float(np.corrcoef(p0[ite], g["Y"][m][ite])[0, 1]) if len(ite) > 2 else np.nan, n_test_segments=len(segs),
                       RMSE_test_annual_rate=float(np.sqrt(np.mean((segs[:, 0] - segs[:, 1]) ** 2))) if len(segs) else np.nan,
                       bias_test_annual_rate=float(np.mean(segs[:, 0] - segs[:, 1])) if len(segs) else np.nan)
            rows.append(dict(heldout=out_c, member=m, seed=seed, epochs_run=ep + 1, best_epoch=best_ep + 1, val_loss_train_glaciers=best,
                             dSMB_ml=dml, dSMB_teacher=dte, ratio=dml / dte, r_val_daily_heldout=float(np.corrcoef(p0[iv][ok], yv[ok])[0, 1]) if ok.sum() > 10 else np.nan,
                             RMSE_val_daily_heldout=float(np.sqrt(np.mean((p0[iv][ok] - yv[ok]) ** 2))) if ok.sum() else np.nan, sec=time.time() - ts, **tst))
        pd.DataFrame(rows).to_csv(OUT / f"fold_{out_c}_seed{seed}.csv", index=False)
        R = pd.DataFrame(rows)
        print(f"fold {out_c} seed {seed}: ep {ep + 1} best {best_ep + 1} val {best:.3f}; median ratio {R.ratio.median():.3f}, "
              f"dSMB>=0 {int((R.dSMB_ml >= 0).sum())}/{len(R)}, r_val {R.r_val_daily_heldout.median():.2f} ({time.time() - ts:.0f} s)", flush=True)
print(f"all done in {time.time() - t0:.0f} s")
