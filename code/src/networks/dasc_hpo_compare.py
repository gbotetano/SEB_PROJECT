"""DASC R0 / R0b: final configuration per network NEXT TO the P6 candidates; never chosen with test.
 - The main results of the report stay with the DEFAULT configuration (fixed before test was opened).
 - P6 = course hyperparameter search, chosen with val only; R0b re-evaluates its 3 best + default with 10 seeds (val only) and decides
   (dasc_hpo_r0b/R0b_decision.yaml). Test is shown ONLY for the final configuration: if the default stays, its test numbers are the P0b ones
   (10 seeds x 84 members, ml_student_stop15n); otherwise those of the final run (dasc_hpo_r0b/final_<NET>, 10 seeds x 84 members).
 - The cancelled one-seed winner runs (jobs 1585518-20, dasc_hpo/winner_*; winner_summary.csv) are NOT read.
Writes dasc_hpo_r0b/R0_final_vs_candidates.csv (val for all, test only for the final) and dasc_hpo_r0b/R0_timeline.csv."""
from p2paths import GIA, REPO  # noqa: F401
import glob
import subprocess
from pathlib import Path
import pandas as pd
import yaml

O = Path(GIA + "/model_v8_dev/m2/seb")
R = O / "dasc_hpo_r0b"
H = pd.read_csv(O / "harmonized" / "teacher_dSMB_harmonized.csv").set_index(["code", "member"]).dSMB_teacher_harmonized
DEC = yaml.safe_load(open(R / "R0b_decision.yaml"))
E = pd.read_csv(R / "R0b_reeval.csv")
out = []
for net, d in DEC.items():
    for _, e in E[E.net == net].iterrows():
        out.append(dict(net=net, config=e.config, role="FINAL" if e.config == d["final"] else "candidate (val only)", metric="R0b val score (7 members, 10 seeds)",
                        glacier_equal=e.score_mean, members_pooled=e.score_mean, sd_over_seeds=e.score_sd, source="dasc_hpo_r0b/R0b_reeval.csv"))
    src = O / "ml_student_stop15n" / "rows" if d["final"] == "default" else R / f"final_{net}" / "rows"
    r = pd.concat([pd.read_csv(f) for f in glob.glob(str(src / f"*_{net}_main.csv"))])
    r["ratio_h"] = r.dSMB_ml / [H.loc[(c, int(m))] for c, m in zip(r.code, r.member)]
    pm = r.groupby(["code", "member"]).agg(ratio_h=("ratio_h", "median"), RMSE_val_daily=("RMSE_val_daily", "mean"), r_val_daily=("r_val_daily", "mean"),
                                           RMSE_test_daily=("RMSE_test_daily", "mean"), r_test_daily=("r_test_daily", "mean"),
                                           RMSE_test_annual_rate=("RMSE_test_annual_rate", "mean"), bias_test_annual_rate=("bias_test_annual_rate", "mean"),
                                           n_seeds=("seed", "nunique")).reset_index()
    for k in ["ratio_h", "RMSE_val_daily", "r_val_daily", "RMSE_test_daily", "r_test_daily", "RMSE_test_annual_rate", "bias_test_annual_rate"]:
        f = "median" if k == "ratio_h" else "mean"
        out.append(dict(net=net, config=d["final"], role="FINAL", metric=k + (" (median)" if k == "ratio_h" else ""),
                        glacier_equal=float(getattr(pm.groupby("code")[k], f)().mean()), members_pooled=float(getattr(pm[k], f)()),
                        sd_over_seeds=float(r.groupby(["code", "member"])[k].std().mean()), n_members=len(pm), seeds=int(pm.n_seeds.min()), source=str(src)))
pd.DataFrame(out).to_csv(R / "R0_final_vs_candidates.csv", index=False)


def sacct(j, f="End"):
    o = subprocess.run(["sacct", "-n", "-X", "-P", "-j", j, "-o", f"JobID,{f},State"], capture_output=True, text=True).stdout.strip().splitlines()
    return [x.split("|") for x in o]


def mt(p):
    return pd.Timestamp(Path(p).stat().st_mtime, unit="s").tz_localize("UTC").tz_convert("America/Chicago").strftime("%Y-%m-%d %H:%M:%S")


def gitc(path):
    h, t = subprocess.run(["git", "-C", REPO, "log", "--reverse", "--format=%h|%ci", "--", path], capture_output=True, text=True).stdout.split("\n")[0].split("|")
    return t[:19], "git " + h


tl = [dict(step="0 default ML configuration fixed (ml_student.py defaults, used since the morning runs; ml_student_v3 keeps them)", time="before 2026-12-10 16:56:51",
           evidence="ml_student_v3.py l. 110-112; ml_student_stop15 runs of the morning")]
tl.append(dict(step="1 test opened", time="2026-12-10 16:56:51", evidence="REPORTE_SEB.md"))
for j, e, s in sacct("1585513"):
    tl.append(dict(step="2a P3 structured students: test metrics computed (job dasc_st)", time=e.replace("T", " "), evidence=f"sacct {j} end ({s})"))
for j, e, s in sacct("1585508,1585509,1585510,1585511"):
    tl.append(dict(step="2b P3 ML1/ML2 default configuration: test metrics computed (P0b job)", time=e.replace("T", " "), evidence=f"sacct {j} end ({s})"))
t, ev = gitc("src/dasc_summary.py")
tl.append(dict(step="2c P3 summary first computed (dasc_summary.py committed, run right after)", time=t, evidence=ev))
t, ev = gitc("configs/dasc_hpo.yaml")
tl.append(dict(step="3a P6 defined: search space (24 configurations / network)", time=t, evidence=ev))
tl.append(dict(step="3b P6 defined: selection score", time="2026-12-10 17:04:03", evidence="git e88e265"))
for j, s_, st in sacct("1585516", "Start"):
    tl.append(dict(step="3c P6 search started (GPU, 1 seed, val only)", time=s_.replace("T", " "), evidence=f"sacct {j} start"))
for j, e, st in sacct("1585516"):
    tl.append(dict(step="3d P6 search ended", time=e.replace("T", " "), evidence=f"sacct {j} end"))
tl.append(dict(step="3e one-seed P6 winner written (superseded by R0b; its runs 1585518-20 cancelled; ML2 rows / winner_summary.csv were written but NOT read)",
               time=mt(O / "dasc_hpo" / "winner.yaml"), evidence="file mtime; jobs_m2.txt"))
t, ev = gitc("configs/dasc_hpo_r0b.yaml")
tl.append(dict(step="4a R0b rule fixed (5 seeds)", time=t, evidence=ev))
t, ev = gitc("configs/dasc_hpo_r0b2.yaml")
tl.append(dict(step="4b R0b rule fixed (10 seeds; supersedes 4a)", time=t, evidence=ev))
for j, e, s in sacct("1585521,1585522"):
    tl.append(dict(step="4c R0b re-evaluation runs ended (val only)", time=e.replace("T", " "), evidence=f"sacct {j} end ({s})"))
tl.append(dict(step="5 final configuration chosen (R0b_decision.yaml)", time=mt(R / "R0b_decision.yaml"), evidence="file mtime; " + "; ".join(f"{k}: {v['final']}" for k, v in DEC.items())))
for net, d in DEC.items():
    if d["final"] == "default":
        tl.append(dict(step=f"6 {net} test of the final configuration = default (P0b; computed at step 2b, BEFORE P6; default fixed before test)", time="see 2b", evidence="ml_student_stop15n"))
    else:
        tl.append(dict(step=f"6 {net} test of the final configuration {d['final']} (10 seeds x 84 members)", time=mt(sorted((R / f"final_{net}" / "rows").glob("*.csv"))[-1]), evidence="last row file mtime"))
T = pd.DataFrame(tl)
T.to_csv(R / "R0_timeline.csv", index=False)
pd.set_option("display.width", 250)
print(T.to_string(index=False))
print(pd.DataFrame(out).round(4).to_string(index=False))
