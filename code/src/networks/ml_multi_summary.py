"""Summary of the ML-with-diversity run (leave one glacier out; rule written beforehand in REPORTE_SEB.md): per held-out member, median
over the 10 seeds of the dSMB(+2 K) ratio; then median over the 84 members (each evaluated in the fold where its glacier was held out).
>= 0.5 -> diversity rescues part of the response; <= 0.3 -> it does not. Writes ml_multi_e200/ml_multi_seeds.csv, ml_multi_members.csv,
ml_multi_by_glacier.csv."""
from p2paths import GIA  # noqa: F401  (configs/paths.yaml)
import glob
import pandas as pd

P = GIA + "/model_v8_dev/m2/seb/ml_multi_e200"
A = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(P + "/fold_*.csv"))])
A.to_csv(P + "/ml_multi_seeds.csv", index=False)
M = A.groupby(["heldout", "member"]).agg(ratio=("ratio", "median"), ratio_sd=("ratio", "std"), dS=("dSMB_ml", "median"), dT=("dSMB_teacher", "first"),
                                         r=("r_val_daily_heldout", "median"), best_ep=("best_epoch", "median"), n=("seed", "nunique")).reset_index()
M.to_csv(P + "/ml_multi_members.csv", index=False)
G = M.groupby("heldout").agg(n=("member", "size"), ratio_median=("ratio", "median"), ratio_sd_seeds=("ratio_sd", "median"),
                             frac_dS_ge0=("dS", lambda x: (x >= 0).mean()), r_val=("r", "median"), best_ep=("best_ep", "median"))
G.to_csv(P + "/ml_multi_by_glacier.csv")
med = M.ratio.median()
print(G.round(3).to_string())
print("ALL median ratio %.3f [p10 %.3f, p90 %.3f]; members dSMB>=0 %d/%d; r_val %.2f -> %s" % (
    med, M.ratio.quantile(.1), M.ratio.quantile(.9), (M.dS >= 0).sum(), len(M), M.r.median(),
    "diversity rescues (>= 0.5)" if med >= 0.5 else ("no (<= 0.3)" if med <= 0.3 else "intermediate")))
