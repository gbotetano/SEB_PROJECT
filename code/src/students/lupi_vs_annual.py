"""Effect of the daily privileged information with the SAME structure (Gianella 10-dic): LUPI L2 (daily loss J) vs L2_annual (annual loss only).
Both: Oerlemans student, albedo_free space (9 free parameters: pf, c0, c1, tau, a_ice, a_fresh, a_firn, t_star, d_star), the same 4000 LHS
sets per start, 10 starts (LHS seeds 20261210-19), best of 10 per member by each fit's own loss. Teacher COSIPY, harmonized dSMB.
Paired per member: daily albedo RMSE vs the teacher (train and val days), relative dSMB(+2) error, ratio; per glacier: Spearman (order) and
sd ratio (spread) with a paired member bootstrap. Hierarchical bootstrap (glaciers, then members; 5000; 90 %; seed 20261210) for the paired
means, members pooled and equal weight per glacier. Writes lupi_vs_annual/lupi_vs_annual_members.csv, _paired.csv, _by_glacier.csv."""
from p2paths import GIA  # noqa: F401  (configs/paths.yaml)
import sys as _sys
_sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from p2config import seeds as _seeds  # noqa: E402  (configs/seeds.yaml)
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

O = Path(GIA + "/model_v8_dev/m2/seb")
OUT = O / "lupi_vs_annual"
OUT.mkdir(exist_ok=True)
SEEDS = _seeds()["structured_starts"]
H = pd.read_csv(O / "harmonized" / "teacher_dSMB_harmonized.csv").set_index(["code", "member"]).dSMB_teacher_harmonized
rows = []
for s in SEEDS:
    d = O if s == SEEDS[0] else O / "multistart" / f"s{s}"
    t = pd.read_csv(d / "lupi" / "lupi_members.csv")
    rows.append(t[t.fit.isin(["L2", "L2_annual"])].assign(seed=s))
A = pd.concat(rows, ignore_index=True)
B = A.loc[A.groupby(["fit", "code", "member"]).J.idxmin().values].copy()
B["dT_h"] = [H.loc[(c, int(m))] for c, m in zip(B.code, B.member)]
B["rel"] = (B.dSMB_student - B.dT_h).abs() / B.dT_h.abs()
B["ratio"] = B.dSMB_student / B.dT_h
B.to_csv(OUT / "lupi_vs_annual_members.csv", index=False)
cols = {"rel": "relative dSMB(+2) error", "ratio": "dSMB ratio", "RMSE_albedo_daily_val": "daily albedo RMSE vs teacher, val",
        "RMSE_albedo_daily_train": "daily albedo RMSE vs teacher, train", "RMSE_annual_val": "annual MB RMSE vs teacher, val", "RMSE_mb_daily_train": "daily MB RMSE, train"}
m = B[B.fit == "L2"].merge(B[B.fit == "L2_annual"], on=["code", "member"], suffixes=("_L2", "_ann"))
rng = np.random.default_rng(_seeds()["bootstrap"])
pr = []
for k, lab in cols.items():
    dd = (m[f"{k}_L2"] - m[f"{k}_ann"]).values
    ok = np.isfinite(dd)
    g = {c: dd[(m.code == c).values & ok] for c in m.code.unique() if ((m.code == c).values & ok).any()}
    cs = list(g)
    bp, bg = [], []
    for _ in range(5000):
        pick = rng.choice(len(cs), len(cs))
        parts = [g[cs[i]][rng.integers(0, len(g[cs[i]]), len(g[cs[i]]))] for i in pick]
        bp.append(np.concatenate(parts).mean())
        bg.append(np.mean([p_.mean() for p_ in parts]))
    pr.append(dict(metric=lab, n_members=int(ok.sum()), L2_median=float(np.nanmedian(m[f"{k}_L2"])), L2_annual_median=float(np.nanmedian(m[f"{k}_ann"])),
                   members_pooled_mean_diff_L2_minus_annual=float(dd[ok].mean()), ci90_pooled=f"[{np.percentile(bp, 5):.3f}, {np.percentile(bp, 95):.3f}]",
                   glacier_equal_mean_diff=float(np.mean([v.mean() for v in g.values()])), ci90_glacier_equal=f"[{np.percentile(bg, 5):.3f}, {np.percentile(bg, 95):.3f}]"))
PR = pd.DataFrame(pr)
PR.to_csv(OUT / "lupi_vs_annual_paired.csv", index=False)
bgl = []
for c, g in m.groupby("code"):
    if len(g) < 3:
        continue
    sp = lambda x, y: spearmanr(x, y).correlation  # noqa: E731
    r2, ra = sp(g.dSMB_student_L2, g.dT_h_L2), sp(g.dSMB_student_ann, g.dT_h_L2)
    s2, sa = np.std(g.dSMB_student_L2, ddof=1) / np.std(g.dT_h_L2, ddof=1), np.std(g.dSMB_student_ann, ddof=1) / np.std(g.dT_h_L2, ddof=1)
    bs_r, bs_s = [], []
    for _ in range(2000):
        i = rng.integers(0, len(g), len(g))
        h = g.iloc[i]
        if h.dT_h_L2.nunique() > 2:
            bs_r.append(sp(h.dSMB_student_L2, h.dT_h_L2) - sp(h.dSMB_student_ann, h.dT_h_L2))
            bs_s.append(np.std(h.dSMB_student_L2, ddof=1) / np.std(h.dT_h_L2, ddof=1) - np.std(h.dSMB_student_ann, ddof=1) / np.std(h.dT_h_L2, ddof=1))
    bgl.append(dict(code=c, n=len(g), spearman_L2=r2, spearman_annual=ra, d_spearman=r2 - ra, ci90_d_spearman=f"[{np.nanpercentile(bs_r, 5):.2f}, {np.nanpercentile(bs_r, 95):.2f}]",
                    sd_ratio_L2=s2, sd_ratio_annual=sa, d_sd_ratio=s2 - sa, ci90_d_sd_ratio=f"[{np.nanpercentile(bs_s, 5):.2f}, {np.nanpercentile(bs_s, 95):.2f}]",
                    decides=c in ("SG", "AG", "ANT", "QIC")))
G = pd.DataFrame(bgl)
G.to_csv(OUT / "lupi_vs_annual_by_glacier.csv", index=False)
pd.set_option("display.width", 250)
print(PR.round(3).to_string(index=False))
print(G.round(2).to_string(index=False))
