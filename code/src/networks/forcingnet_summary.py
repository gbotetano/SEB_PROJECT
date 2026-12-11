"""ForcingNet under warming, summary (rule written beforehand in REPORTE_SEB.md): per glacier and month (0 = annual) median and p10-p90 over
the seeds of dRH, dSW, dLW (network), dLW_D1 (physical), dU; prediction holds in a glacier if, annually, the median dSW > 0 and dRH < 0 and the
p10-p90 of neither includes 0. Writes forcingnet/forcingnet_monthly_summary.csv and forcingnet_rule.csv."""
from p2paths import GIA  # noqa: F401  (configs/paths.yaml)
import json
from pathlib import Path
import pandas as pd

P = Path(GIA + "/model_v8_dev/m2/seb/forcingnet")
A = pd.concat([pd.read_csv(f) for f in sorted(P.glob("*_seed*_monthly.csv"))])
J = pd.DataFrame([json.load(open(f)) for f in sorted(P.glob("*_summary.json"))])
q = lambda p: (lambda x: x.quantile(p))
rows = []
for (c, m), g in A.groupby(["code", "month"]):
    d = dict(code=c, month=int(m), n_seeds=g.seed.nunique())
    for v in ["dRH", "dSW", "dLW", "dLW_D1", "dU"]:
        d[f"{v}_median"], d[f"{v}_p10"], d[f"{v}_p90"] = g[v].median(), g[v].quantile(.1), g[v].quantile(.9)
    rows.append(d)
M = pd.DataFrame(rows)
M.to_csv(P / "forcingnet_monthly_summary.csv", index=False)
an = M[M.month == 0].copy()
an["SW_up"] = (an.dSW_median > 0) & (an.dSW_p10 > 0)
an["RH_down"] = (an.dRH_median < 0) & (an.dRH_p90 < 0)
an["prediction_holds"] = an.SW_up & an.RH_down
vr = J.groupby("code").agg(best_epoch_median=("best_epoch", "median"), val_loss_median=("val_loss", "median"),
                           val_RMSE_G=("val_RMSE", lambda s: pd.Series([x.get("G") for x in s]).median()),
                           val_RMSE_LW=("val_RMSE", lambda s: pd.Series([x.get("LWin") for x in s]).median()),
                           val_RMSE_RH=("val_RMSE", lambda s: pd.Series([x.get("RH2") for x in s]).median()),
                           val_RMSE_U=("val_RMSE", lambda s: pd.Series([x.get("U2") for x in s]).median()),
                           seconds_median=("seconds", "median")).reset_index()
an = an.merge(vr, on="code")
an.to_csv(P / "forcingnet_rule.csv", index=False)
pd.set_option("display.width", 250)
print(an.round(2).to_string(index=False))
print("glaciers where the prediction holds:", int(an.prediction_holds.sum()), "of", len(an))
print(M[M.month > 0].pivot_table(index="code", columns="month", values="dSW_median").round(1).to_string())
print(M[M.month > 0].pivot_table(index="code", columns="month", values="dRH_median").round(1).to_string())
