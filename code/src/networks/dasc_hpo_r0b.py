"""DASC R0b (rule in configs/dasc_hpo_r0b2.yaml, written before running): re-evaluation of the 3 best P6 configurations of each network and the
default with the 10 seeds 20261210-19 on the 7 selected members, VAL ONLY (the runs have no test column: input cut at the last val day).
Per seed: score = mean over the 7 members of RMSE_val_daily(config, seed) / RMSE_val_daily(default, seed 20261210, input cut at val) (P6 reference).
Mean and sd (ddof 1) over the seeds. A candidate replaces the default only if mean_default - mean_cand > max(sd_cand, sd_default); several -> lowest
mean; otherwise tie and the default stays. Reads NO test metric. Writes dasc_hpo_r0b/R0b_reeval.csv, R0b_decision.yaml and
dasc_hpo_r0b/P6_table_24_plus_4.csv (the 24 one-seed trials + the 4 re-evaluated, per network)."""
from p2paths import GIA, REPO  # noqa: F401
import sys as _sys
_sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from p2config import seeds as _seeds  # noqa: E402  (configs/seeds.yaml)
from p2config import load_yaml  # noqa: E402  (placeholders of configs/ expanded from configs/paths.yaml)
import glob
from pathlib import Path
import numpy as np
import pandas as pd
import yaml

O = Path(GIA + "/model_v8_dev/m2/seb")
R = O / "dasc_hpo_r0b"
C = load_yaml(REPO + "/configs/dasc_hpo_r0b2.yaml")
SEL = C["members"]
ref = pd.concat([pd.read_csv(f) for f in glob.glob(str(O / "dasc_hpo" / "provenance_default_nofull" / "rows" / "*.csv"))]).set_index(["model", "code"]).RMSE_val_daily
TESTCOLS = ("RMSE_test", "r_test", "bias_test", "n_test")
rows, per_seed = [], []
for net, cands in C["candidates"].items():
    for lab, h in cands.items():
        fs = glob.glob(str(R / f"{net}_{lab}" / "rows" / "*.csv")) + glob.glob(str(R / f"{net}_{lab}_s15" / "rows" / "*.csv"))
        if not fs:
            continue
        x = pd.concat([pd.read_csv(f) for f in fs])
        assert not any(c.startswith(TESTCOLS) for c in x.columns), "a re-evaluation file has test columns"
        x["rel"] = [r.RMSE_val_daily / ref.loc[(net, r.code)] for _, r in x.iterrows()]
        s = x.groupby("seed").agg(score=("rel", "mean"), n_members=("code", "nunique"), best_epoch_median=("best_epoch", "median"))
        for sd_, r in s.iterrows():
            per_seed.append(dict(net=net, config=lab, seed=sd_, **r.to_dict()))
        full = s[s.n_members == 7]
        rows.append(dict(net=net, config=lab, **h, n_seeds=len(full), seeds_complete=sorted(full.index.tolist()) == C["seeds"],
                         score_mean=float(full.score.mean()), score_sd=float(full.score.std(ddof=1)), score_min=float(full.score.min()), score_max=float(full.score.max()),
                         best_epoch_median=float(x.best_epoch.median())))
E = pd.DataFrame(rows)
E.to_csv(R / "R0b_reeval.csv", index=False)
pd.DataFrame(per_seed).to_csv(R / "R0b_per_seed.csv", index=False)
dec = {}
for net, g in E.groupby("net"):
    d = g[g.config == "default"].iloc[0]
    ok = g[(g.config != "default") & ((d.score_mean - g.score_mean) > np.maximum(g.score_sd, d.score_sd))]
    if not g.seeds_complete.all():
        dec[net] = dict(final="undecided", reason="re-evaluation incomplete (not all 10 seeds x 7 members)")
    elif len(ok):
        w = ok.sort_values("score_mean").iloc[0]
        dec[net] = dict(final=str(w.config), reason=f"mean {w.score_mean:.4f} vs default {d.score_mean:.4f}; margin {d.score_mean - w.score_mean:.4f} > max sd "
                                                    f"{max(w.score_sd, d.score_sd):.4f}")
    else:
        b = g[g.config != "default"].sort_values("score_mean").iloc[0]
        dec[net] = dict(final="default", reason=f"tie: best candidate {b.config} mean {b.score_mean:.4f} vs default {d.score_mean:.4f}; margin "
                                               f"{d.score_mean - b.score_mean:.4f} <= max sd {max(b.score_sd, d.score_sd):.4f}")
yaml.safe_dump(dec, open(R / "R0b_decision.yaml", "w"), sort_keys=False)
T = pd.read_csv(O / "dasc_hpo" / "hpo_trials.csv")
T24 = T[["net", "trial", "hidden", "layers", "lr", "dropout", "weight_decay", "seq", "n_params", "score", "median_best_epoch"]].assign(
    stage=f"P6 search, 1 seed ({_seeds()['p6']['trial']})", config=lambda d: "t" + d.trial.astype(int).astype(str).str.zfill(2), score_sd=np.nan, n_seeds=1)
E4 = E.assign(stage=f"R0b re-evaluation, {len(_seeds()['r0b'])} seeds ({_seeds()['r0b'][0]}-{str(_seeds()['r0b'][-1])[-2:]})", score=E.score_mean, trial=np.nan, n_params=np.nan, median_best_epoch=E.best_epoch_median)
cols = ["net", "stage", "config", "trial", "hidden", "layers", "lr", "dropout", "weight_decay", "seq", "n_params", "n_seeds", "score", "score_sd", "median_best_epoch"]
pd.concat([T24[cols], E4[cols]], ignore_index=True).sort_values(["net", "stage", "score"]).to_csv(R / "P6_table_24_plus_4.csv", index=False)
pd.set_option("display.width", 250)
print(E.drop(columns=["seeds_complete"]).round(4).to_string(index=False))
print(dec)
