"""Pure-ML student summary (rules written beforehand in REPORTE_SEB.md). Per member, model and variant: mean, sd and median over the seeds of
dSMB_ML and of the ratio dSMB_ML / dSMB_teacher; val metrics (median over seeds). Prediction rule (decided with ML1 main): median over the 84
members of the per-member MEDIAN-over-seeds ratio <= 0.3 -> 'saturation'. Also with only the first 5 seeds. Convergence curve: the 7 main
members (configs/ml_student.yaml), N = 5, 10, 20, 50, 100 first seeds: median and p10-p90 of the ratio and of the daily / annual val RMSE.
Writes ml_student/ml_members_seeds.csv, ml_rule.csv, ml_by_glacier.csv, ml_convergence.csv."""
from p2paths import GIA, V8DIR, REPO  # noqa: F401  (configs/paths.yaml)
from p2config import load_yaml  # noqa: E402  (placeholders of configs/ expanded from configs/paths.yaml)
import re
from pathlib import Path
import numpy as np
import pandas as pd
import yaml

import os
P = Path(os.environ.get("ML_OUT", GIA + "/model_v8_dev/m2/seb/ml_student"))
CF = load_yaml(REPO + "/configs/ml_student.yaml")
fs = sorted((P / "rows").glob("*.csv"))
A = pd.concat([pd.read_csv(f).assign(chunk=bool(re.search(r"_c[0-9]+\.csv$", f.name))) for f in fs], ignore_index=True)
A = A.drop_duplicates(["code", "member", "model", "variant", "seed"])
seeds10 = CF["seeds_all_members"]
S = A[A.seed.isin(seeds10)]


def per_member(S):
    return S.groupby(["model", "variant", "code", "member"]).agg(n_seeds=("seed", "nunique"), dSMB_teacher=("dSMB_teacher", "first"),
                                                                 dSMB_ml_mean=("dSMB_ml", "mean"), dSMB_ml_sd=("dSMB_ml", "std"), dSMB_ml_median=("dSMB_ml", "median"),
                                                                 ratio_mean=("ratio", "mean"), ratio_sd=("ratio", "std"), ratio_median=("ratio", "median"),
                                                                 RMSE_val_annual=("RMSE_val_annual", "median"), bias_val_annual=("bias_val_annual", "median"),
                                                                 r_val_annual=("r_val_annual", "median"), RMSE_val_daily=("RMSE_val_daily", "median"),
                                                                 r_val_daily=("r_val_daily", "median"), best_epoch_median=("best_epoch", "median"),
                                                                 frac_days_T2_above_train_max=("frac_days_T2_above_train_max", "first")).reset_index()


M = per_member(S)
M.to_csv(P / "ml_members_seeds.csv", index=False)
M5 = per_member(S[S.seed.isin(seeds10[:5])])
rule = []
for (mo, v), g in M.groupby(["model", "variant"]):
    g5 = M5[(M5.model == mo) & (M5.variant == v)]
    med, med5 = g.ratio_median.median(), g5.ratio_median.median()
    rule.append(dict(model=mo, variant=v, n_members=len(g), seeds_per_member_min=int(g.n_seeds.min()), median_ratio_10seeds=med,
                     p10=g.ratio_median.quantile(.1), p90=g.ratio_median.quantile(.9), median_ratio_5seeds=med5,
                     median_between_seed_sd_of_ratio=g.ratio_sd.median(), frac_members_ratio_le_0p3=(g.ratio_median <= 0.3).mean(),
                     median_frac_days_out_of_range=g.frac_days_T2_above_train_max.median(),
                     RMSE_val_annual_median=g.RMSE_val_annual.median(), bias_val_annual_median=g.bias_val_annual.median(), r_val_daily_median=g.r_val_daily.median(),
                     verdict=("saturation (prediction holds)" if med <= 0.3 else "prediction fails") + (" [DECIDES]" if (mo, v) == ("ML1", "main") else ""),
                     verdict_5seeds="<= 0.3" if med5 <= 0.3 else "> 0.3"))
R = pd.DataFrame(rule)
R.to_csv(P / "ml_rule.csv", index=False)
G = M.groupby(["model", "variant", "code"]).agg(n=("member", "size"), ratio_median=("ratio_median", "median"), ratio_sd_seeds=("ratio_sd", "median"),
                                                 frac_out=("frac_days_T2_above_train_max", "median"), RMSE_val_annual=("RMSE_val_annual", "median"),
                                                 r_val_daily=("r_val_daily", "median")).reset_index()
G.to_csv(P / "ml_by_glacier.csv", index=False)
cv = []
for c, m in CF["convergence_curve"]["members"].items():
    for mo in CF["convergence_curve"]["models"]:
        g = A[(A.code == c) & (A.member == m) & (A.model == mo) & (A.variant == "main")].sort_values("seed")
        for N in CF["convergence_curve"]["N"]:
            h = g[g.seed.isin(CF["convergence_curve"]["seeds"][:N])]
            if len(h) < N:
                cv.append(dict(code=c, member=m, model=mo, N=N, n_available=len(h)))
                continue
            cv.append(dict(code=c, member=m, model=mo, N=N, n_available=len(h), ratio_median=h.ratio.median(), ratio_p10=h.ratio.quantile(.1),
                           ratio_p90=h.ratio.quantile(.9), RMSE_val_daily_median=h.RMSE_val_daily.median(), RMSE_val_daily_p10=h.RMSE_val_daily.quantile(.1),
                           RMSE_val_daily_p90=h.RMSE_val_daily.quantile(.9), RMSE_val_annual_median=h.RMSE_val_annual.median(),
                           RMSE_val_annual_p10=h.RMSE_val_annual.quantile(.1), RMSE_val_annual_p90=h.RMSE_val_annual.quantile(.9)))
CV = pd.DataFrame(cv)
CV.to_csv(P / "ml_convergence.csv", index=False)
pd.set_option("display.width", 250)
print(R.round(3).to_string(index=False))
print(G[G.variant == "main"].round(3).to_string(index=False))
print(CV.round(3).to_string(index=False))
