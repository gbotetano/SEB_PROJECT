"""DASC P6 provenance: makes it checkable that the P6 choice uses only permitted data (train for fitting / stopping, teacher VAL for selection).
Read-only on the outputs. Writes dasc_hpo/P6_provenance_dates.csv, P6_provenance_checks.csv, P6_reference_full_vs_nofull.csv.
 1. Dates: test opening (REPORTE_SEB.md) and the git commit time of every P6 definition file (search space, selection rule, driver,
    selection code), the first trial log line and the winner file.
 2. Trial rows: every trial row has NO test column (ML_FULL unset: input cut at the last VAL day, test never simulated) and stop_set train15n.
 3. Reference of the score (default configuration, P0b, seed 20261210, run with ML_FULL=1): its RMSE_val_daily is compared with the same
    configuration re-run WITHOUT ML_FULL (dasc_hpo/provenance_default_nofull, 10-dic 17:29), i.e. with input cut at the last VAL day.
 4. The score is recomputed from RMSE_val_daily only and compared with dasc_hpo/hpo_trials.csv (if present)."""
from p2paths import GIA, REPO  # noqa: F401
import sys as _sys
_sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from p2config import seeds as _seeds  # noqa: E402  (configs/seeds.yaml)
from p2config import load_yaml  # noqa: E402  (placeholders of configs/ expanded from configs/paths.yaml)
import glob
import subprocess
from pathlib import Path
import numpy as np
import pandas as pd
import yaml

O = Path(GIA + "/model_v8_dev/m2/seb")
HP = O / "dasc_hpo"
C = load_yaml(REPO + "/configs/dasc_hpo.yaml")
SEL = C["members"]
TEST_OPEN = "2026-12-10 16:56:51"


def gitlog(path):
    out = subprocess.run(["git", "-C", REPO, "log", "--reverse", "--format=%h|%ci|%s", "--", path], capture_output=True, text=True).stdout.strip().splitlines()
    return [ln.split("|", 2) for ln in out]


dates = [dict(item="test opened (REPORTE_SEB.md)", time=TEST_OPEN, commit="", subject="")]
for p, what in (("configs/dasc_hpo.yaml", "search space (24 configs / network) and selection rule"), ("slurm/gpu_hpo.sbatch", "GPU driver"),
                ("src/dasc_hpo_select.py", "selection code")):
    for h, t, s in gitlog(p):
        dates.append(dict(item=f"{p}: {what}", time=t, commit=h, subject=s))
for j, what in (("1585516", "GPU search job"),):
    se = subprocess.run(["sacct", "-n", "-X", "-P", "-j", j, "-o", "Submit,Start,End,State"], capture_output=True, text=True).stdout.strip().split("|")
    for lab_, v in zip(("submitted", "started", "ended"), se[:3]):
        dates.append(dict(item=f"{what} {j} {lab_} (sacct; state {se[3]})", time=v.replace("T", " "), commit="", subject=""))
for f in ("hpo_trials.csv", "winner.yaml"):
    if (HP / f).exists():
        dates.append(dict(item=f"dasc_hpo/{f} written", time=pd.Timestamp((HP / f).stat().st_mtime, unit="s").tz_localize("UTC").tz_convert("America/Chicago").strftime("%Y-%m-%d %H:%M:%S"), commit="", subject=""))
pd.DataFrame(dates).to_csv(HP / "P6_provenance_dates.csv", index=False)
# 2. trial rows
rows = []
for d in sorted(HP.glob("ML*_t*")):
    for f in (d / "rows").glob("*.csv"):
        r = pd.read_csv(f)
        rows.append(dict(trial_dir=d.name, file=f.name, has_test_columns=any(c.startswith(("RMSE_test", "r_test", "bias_test", "n_test")) for c in r.columns),
                         stop_set=str(r.stop_set.iloc[0]), n_rows=len(r)))
T = pd.DataFrame(rows)
# 3. reference with / without the test-period input
ref = pd.concat([pd.read_csv(f) for f in glob.glob(str(O / "ml_student_stop15n" / "rows" / "*.csv"))])
ref = ref[(ref.seed == _seeds()["p6"]["reference"]) & ref.apply(lambda r: SEL.get(r.code) == r.member, axis=1)][["model", "code", "member", "RMSE_val_daily", "best_epoch", "epochs_run"]]
nf = pd.concat([pd.read_csv(f) for f in glob.glob(str(HP / "provenance_default_nofull" / "rows" / "*.csv"))])[["model", "code", "member", "RMSE_val_daily", "best_epoch", "epochs_run"]]
R = ref.merge(nf, on=["model", "code", "member"], suffixes=("_P0b_full", "_nofull"))
R["abs_diff_RMSE_val_daily"] = (R.RMSE_val_daily_P0b_full - R.RMSE_val_daily_nofull).abs()
R.to_csv(HP / "P6_reference_full_vs_nofull.csv", index=False)
checks = [dict(check="trial result files", value=len(T), ok=len(T) > 0),
          dict(check="trial files with any test column", value=int(T.has_test_columns.sum()) if len(T) else -1, ok=len(T) > 0 and not T.has_test_columns.any()),
          dict(check="trial files with stop_set != train15n", value=int((T.stop_set != "train15n").sum()) if len(T) else -1, ok=len(T) > 0 and (T.stop_set == "train15n").all()),
          dict(check="reference: max |RMSE_val_daily(P0b, input to end of test) - RMSE_val_daily(input cut at last val day)|", value=float(R.abs_diff_RMSE_val_daily.max()),
               ok=bool(R.abs_diff_RMSE_val_daily.max() < 1e-9)),
          dict(check="reference: same best_epoch in both", value=int((R.best_epoch_P0b_full == R.best_epoch_nofull).sum()), ok=bool((R.best_epoch_P0b_full == R.best_epoch_nofull).all()))]
if (HP / "hpo_trials.csv").exists():
    H = pd.read_csv(HP / "hpo_trials.csv")
    rr = nf.set_index(["model", "code"]).RMSE_val_daily
    diffs = []
    for _, t in H[H.n_members == 7].iterrows():
        x = pd.concat([pd.read_csv(f) for f in glob.glob(str(HP / f"{t.net}_t{int(t.trial):02d}" / "rows" / "*.csv"))])
        diffs.append(abs(np.mean([r.RMSE_val_daily / rr.loc[(t.net, r.code)] for _, r in x.iterrows()]) - t.score))
    checks.append(dict(check="score recomputed from RMSE_val_daily only with the no-test reference: max |diff| vs hpo_trials.csv", value=float(max(diffs)), ok=bool(max(diffs) < 1e-9)))
pd.DataFrame(checks).to_csv(HP / "P6_provenance_checks.csv", index=False)
pd.set_option("display.width", 250)
print(pd.DataFrame(dates).to_string(index=False))
print(pd.DataFrame(checks).to_string(index=False))
print(R.round(6).to_string(index=False))
