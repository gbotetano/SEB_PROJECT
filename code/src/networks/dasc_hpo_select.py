"""DASC P6: table of the 24 random-search trials per network and the winner (rule in configs/dasc_hpo.yaml, fixed before running):
score = mean over the 7 selected members of RMSE_val_daily(trial) / RMSE_val_daily(default configuration, P0b, seed 20261210); lower is better;
ties -> fewer parameters. Mode 'select' writes dasc_hpo/hpo_trials.csv, dasc_hpo/winner.yaml and dasc_hpo/winner_tasks_node<k>.txt;
mode 'summary' summarizes the winner runs (5 seeds x 84 members): dSMB(+2) ratio (harmonized teacher), val and test metrics, two summaries."""
from p2paths import GIA, REPO  # noqa: F401  (configs/paths.yaml)
import sys as _sys
_sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from p2config import seeds as _seeds  # noqa: E402  (configs/seeds.yaml)
from p2config import load_yaml  # noqa: E402  (placeholders of configs/ expanded from configs/paths.yaml)
import glob
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import yaml

O = Path(GIA + "/model_v8_dev/m2/seb")
HP = O / "dasc_hpo"
C = load_yaml(REPO + "/configs/dasc_hpo.yaml")
SEL = C["members"]
MODE = sys.argv[1] if len(sys.argv) > 1 else "select"


def npar(net, t):
    h, L = t["hidden"], t["layers"]
    if net == "ML1":
        p, nin = 0, 2
        for _ in range(L):
            p += 4 * h * (nin + h) + 8 * h
            nin = h
        return p + h + 1
    p, nin = 0, 8
    for _ in range(L):
        p += nin * h + h
        nin = h
    return p + h + 1


if MODE == "select":
    ref = pd.concat([pd.read_csv(f) for f in glob.glob(str(O / "ml_student_stop15n" / "rows" / "*.csv"))])
    ref = ref[(ref.seed == _seeds()["p6"]["reference"]) & ref.apply(lambda r: SEL.get(r.code) == r.member, axis=1)].set_index(["model", "code"]).RMSE_val_daily
    rows, win = [], {}
    for net in ("ML1", "ML2"):
        for t in C["trials"][net]:
            fs = glob.glob(str(HP / f"{net}_t{t['trial']:02d}" / "rows" / "*.csv"))
            if not fs:
                rows.append(dict(net=net, **t, n_members=0))
                continue
            r = pd.concat([pd.read_csv(f) for f in fs])
            rel = [float(x.RMSE_val_daily / ref.loc[(net, x.code)]) for _, x in r.iterrows()]
            rows.append(dict(net=net, **t, n_members=len(r), score=float(np.mean(rel)), mean_RMSE_val_daily=float(r.RMSE_val_daily.mean()),
                             median_best_epoch=float(r.best_epoch.median()), n_params=npar(net, t), median_ratio_dSMB_selected=float(r.ratio.median())))
    T = pd.DataFrame(rows)
    T.to_csv(HP / "hpo_trials.csv", index=False)
    for net in ("ML1", "ML2"):
        g = T[(T.net == net) & (T.n_members == 7)].sort_values(["score", "n_params"])
        win[net] = {k: (float(v) if isinstance(v, (float, np.floating)) else int(v)) for k, v in g.iloc[0][["trial", "hidden", "layers", "lr", "dropout", "weight_decay"] + (["seq"] if net == "ML1" else [])].items()}
        win[net]["score"] = float(g.iloc[0].score)
    yaml.safe_dump(win, open(HP / "winner.yaml", "w"), sort_keys=False)
    CT = pd.read_csv(GIA + "/benchmark_v8/results/cosipy_hru_T2_members_v21.csv")
    cmds = []
    for net, w in win.items():
        for c, m in zip(CT.code, CT.member.astype(int)):
            cmds.append(f"ML_STOP=train15n ML_FULL=1 ML_SEEDS={','.join(map(str, _seeds()['curves_shown']))} ML_OUT={HP}/winner_{net} ML_HIDDEN={w['hidden']} "
                        f"ML_LAYERS={w['layers']} ML_LR={w['lr']} ML_DROPOUT={w['dropout']} ML_WD={w['weight_decay']} ML_SEQ={w.get('seq', 365)} "
                        f"python -u src/ml_student_v3.py {c} {m} {net} main 300")
    for k in range(3):
        (HP / f"winner_tasks_node{k}.txt").write_text("\n".join(cmds[k::3]) + "\n")
    pd.set_option("display.width", 250)
    print(T.sort_values(["net", "score"]).round(3).to_string(index=False))
    print(win)
else:
    H = pd.read_csv(O / "harmonized" / "teacher_dSMB_harmonized.csv").set_index(["code", "member"]).dSMB_teacher_harmonized
    out = []
    for net in ("ML1", "ML2"):
        fs = glob.glob(str(HP / f"winner_{net}" / "rows" / "*.csv"))
        if not fs:
            continue
        r = pd.concat([pd.read_csv(f) for f in fs])
        r["ratio_h"] = r.dSMB_ml / [H.loc[(c, int(m))] for c, m in zip(r.code, r.member)]
        pm = r.groupby(["code", "member"]).agg(**{k: (k, "mean") for k in ("ratio_h", "RMSE_val_daily", "r_val_daily", "RMSE_test_daily", "r_test_daily",
                                                                           "RMSE_test_annual_rate", "bias_test_annual_rate")},
                                                ratio_sd=("ratio_h", "std"), n_seeds=("seed", "nunique")).reset_index()
        pm["ratio_median"] = r.groupby(["code", "member"]).ratio_h.median().values
        pm.to_csv(HP / f"winner_{net}_members.csv", index=False)
        for k in ("ratio_median", "RMSE_val_daily", "r_val_daily", "RMSE_test_daily", "r_test_daily", "RMSE_test_annual_rate", "bias_test_annual_rate"):
            out.append(dict(net=net, metric=k, glacier_equal=float(pm.groupby("code")[k].median().mean()) if k == "ratio_median" else float(pm.groupby("code")[k].mean().mean()),
                            members_pooled=float(pm[k].median()) if k == "ratio_median" else float(pm[k].mean()), n_members=len(pm), seeds=int(pm.n_seeds.min()),
                            mean_sd_over_seeds_ratio=float(pm.ratio_sd.mean())))
    S = pd.DataFrame(out)
    S.to_csv(HP / "winner_summary.csv", index=False)
    print(S.round(3).to_string(index=False))
