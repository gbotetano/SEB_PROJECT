"""R3: compares the from-scratch re-runs (<out>/r3, prepared by r3_prepare.py) with the DELIVERED outputs, column by column: max absolute
difference of every numeric column and equality of every text column, on the rows of the re-run members / seeds. Timing columns (wall-clock
seconds) are listed apart: they are not results. Nothing delivered is modified. Writes <out>/r3/R3_compare.csv (one row per file x column)
and <out>/r3/R3_summary.csv (one row per model)."""
import glob
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p2paths import OUT, REPO  # noqa: E402
from p2config import load_yaml, seeds  # noqa: E402

S = seeds()
R = load_yaml(Path(REPO) / "configs" / "r3.yaml")
MEM = {(c, int(m)) for c, m in R["members"].items()}
O, O3 = Path(OUT), Path(OUT) / "r3"
TIMING = {"sec", "seconds", "time_s", "train_seconds", "elapsed_s", "wall_s"}
rows = []


def cmp(model, label, a, b, keys):
    """a = delivered, b = re-run; both DataFrames already restricted to the compared rows."""
    if a is None or b is None or not len(b):
        rows.append(dict(model=model, file=label, column="(file)", n=0, status="MISSING re-run or delivered"))
        return
    a, b = a.set_index(keys).sort_index(), b.set_index(keys).sort_index()
    common = a.index.intersection(b.index)
    if len(common) != len(b) or len(common) != len(a):
        rows.append(dict(model=model, file=label, column="(rows)", n=len(common), status=f"row sets differ: delivered {len(a)}, re-run {len(b)}"))
    a, b = a.loc[common], b.loc[common]
    for col in a.columns.intersection(b.columns):
        x, y = a[col], b[col]
        kind = "timing (not a result)" if col in TIMING or col.endswith("_sec") else ""
        if pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y):
            xv, yv = x.to_numpy(float), y.to_numpy(float)
            both_nan = np.isnan(xv) & np.isnan(yv)
            d = np.abs(xv - yv)[~both_nan]
            nan_mismatch = int((np.isnan(xv) != np.isnan(yv)).sum())
            rows.append(dict(model=model, file=label, column=col, n=len(x), max_abs_diff=float(np.nanmax(d)) if len(d) else 0.0,
                             nan_mismatch=nan_mismatch, kind=kind))
        else:
            rows.append(dict(model=model, file=label, column=col, n=len(x), text_mismatch=int((x.fillna("<NA>").astype(str).to_numpy() != y.fillna("<NA>").astype(str).to_numpy()).sum()), kind=kind))
    for col in a.columns.symmetric_difference(b.columns):
        meta = col in {"hidden", "layers", "dropout", "lr", "weight_decay", "seq"}   # hyperparameter echo columns added to ml_student_v3 after P0b ran
        rows.append(dict(model=model, file=label, column=col, n=0, kind="metadata column added after the delivered run" if meta else "",
                         status=None if meta else "column only in " + ("delivered" if col in a.columns else "re-run")))


def rd(p):
    return pd.read_csv(p) if Path(p).exists() else None


def sub(df, member_col="member"):
    return None if df is None else df[[(c, int(m)) in MEM for c, m in zip(df.code, df[member_col])]]


# DD / PDD (deterministic grid search)
a = rd(O / "p0" / "ti_teacher_dSMB.csv")
b = rd(O3 / "p0" / "ti_teacher_dSMB.csv")
cmp("DD (ti_teacher)", "p0/ti_teacher_dSMB.csv", sub(a[a.teacher == "COSIPY"]) if a is not None else None, b, ["code", "teacher", "member"])
# Oerlemans main and LUPI L2, 10 starts
for k, s in enumerate(S["structured_starts"]):
    st = load_yaml(Path(REPO) / "configs" / ("student_oerlemans.yaml" if k == 0 else f"multistart/student_oerlemans_s{s}.yaml"))
    lu = load_yaml(Path(REPO) / "configs" / ("lupi.yaml" if k == 0 else f"multistart/lupi_s{s}.yaml"))
    a = rd(Path(st["out_dir"]) / "student_oerlemans_dSMB.csv")
    b = rd(O3 / "student" / f"s{s}" / "student_oerlemans_dSMB.csv")
    f = lambda d: None if d is None else sub(d[(d.teacher == "COSIPY") & (d.variant == "main")])  # noqa: E731
    cmp("Oerlemans main", f"start {s}: student_oerlemans_dSMB.csv", f(a), f(b), ["code", "teacher", "variant", "member"])
    a = rd(Path(lu["out_dir"]) / "lupi_members.csv")
    b = rd(O3 / "lupi" / f"s{s}" / "lupi_members.csv")
    f = lambda d: None if d is None else sub(d[d.fit == "L2"])  # noqa: E731
    cmp("LUPI L2", f"start {s}: lupi_members.csv", f(a), f(b), ["code", "member", "fit"])
# ML1 / ML2 (P0b, 10 seeds): rows, per-epoch history, saved daily predictions
for code, m in R["members"].items():
    for net in ("ML1", "ML2"):
        nm = f"{code}_m{m:04d}_{net}_main"
        cmp(net, f"rows/{nm}.csv", rd(O / "ml_student_stop15n" / "rows" / f"{nm}.csv"), rd(O3 / "ml" / "rows" / f"{nm}.csv"), ["seed"])
        cmp(net, f"hist/{nm}_hist.csv", rd(O / "ml_student_stop15n" / "hist" / f"{nm}_hist.csv"), rd(O3 / "ml" / "hist" / f"{nm}_hist.csv"), ["seed", "epoch"])
        pa, pb = O / "ml_student_stop15n" / "pred" / f"{nm}.npz", O3 / "ml" / "pred" / f"{nm}.npz"
        if pa.exists() and pb.exists():
            za, zb = np.load(pa), np.load(pb)
            for k in za.files:
                if za[k].dtype.kind in "fiu":
                    rows.append(dict(model=net, file=f"pred/{nm}.npz", column=k, n=int(za[k].size),
                                     max_abs_diff=float(np.nanmax(np.abs(za[k].astype(float) - zb[k].astype(float)))) if za[k].shape == zb[k].shape else np.inf))
                else:
                    rows.append(dict(model=net, file=f"pred/{nm}.npz", column=k, n=int(za[k].size), text_mismatch=int((za[k] != zb[k]).sum())))
# ForcingNet (v8b), seeds 20261210-14 (delivered forcingnet_hist, job 1585512) and 20261215-19 (forcingnet_hist_s15, job 1585517);
# also vs the report's ForcingNet-under-warming run (forcingnet/, forcingnet_v8.py, job 1585453): monthly and summary
fn = S["forcingnet"]
for grp, d3, dd, mdl in ((fn[:5], "fnet4_a", "forcingnet_hist", "ForcingNet"), (fn[5:], "fnet4_b", "forcingnet_hist_s15", "ForcingNet"),
                         (fn[:5], "fnet_a", "forcingnet_hist", "ForcingNet, 1 CPU thread (not the delivered setting)"),
                         (fn[5:], "fnet_b", "forcingnet_hist_s15", "ForcingNet, 1 CPU thread (not the delivered setting)")):
    for code in R["forcingnet_codes"]:
        a, b = rd(O / dd / f"{code}_hist.csv"), rd(O3 / d3 / f"{code}_hist.csv")
        cmp(mdl, f"{dd}/{code}_hist.csv", a, b, ["seed", "epoch"])
        for s in grp:
            for ref, lab in ((O / dd, dd), (O / "forcingnet", "forcingnet (report run, v8)")):
                a, b = rd(ref / f"{code}_seed{s}_monthly.csv"), rd(O3 / d3 / f"{code}_seed{s}_monthly.csv")
                if a is not None and b is not None:
                    keys = [c for c in ("month", "year", "var", "variable") if c in a.columns] or [a.columns[0]]
                    cmp(mdl, f"{lab}/{code}_seed{s}_monthly.csv", a, b, keys)
                ja, jb = ref / f"{code}_seed{s}_summary.json", O3 / d3 / f"{code}_seed{s}_summary.json"
                if ja.exists() and jb.exists():
                    fa = pd.json_normalize(json.loads(ja.read_text())).assign(_k=0)
                    fb = pd.json_normalize(json.loads(jb.read_text())).assign(_k=0)
                    fa = fa[[c for c in fa.columns if not isinstance(fa[c].iloc[0], list)]]
                    fb = fb[[c for c in fb.columns if not isinstance(fb[c].iloc[0], list)]]
                    cmp(mdl, f"{lab}/{code}_seed{s}_summary.json", fa, fb, ["_k"])
# ML1 multi-glacier (LOGO), seed 20261210 (GPU, as job 1585491), and one P6 trial on GPU (ML1 t04, ZON 793, seed 20261210)
for f in sorted((O3 / "ml_multi").glob("fold_*_seed*.csv")):
    a = rd(O / "ml_multi_e200" / f.name)
    keys = [c for c in ("code", "member", "seed") if a is not None and c in a.columns]
    cmp("ML1 multi-glacier (seed 20261210)", f"ml_multi_e200/{f.name}", a, rd(f), keys)
cmp("P6 trial on GPU (ML1 t04, ZON 793)", "dasc_hpo/ML1_t04/rows/ZON_m0793_ML1_main.csv", rd(O / "dasc_hpo" / "ML1_t04" / "rows" / "ZON_m0793_ML1_main.csv"),
    rd(O3 / "p6_ML1_t04" / "rows" / "ZON_m0793_ML1_main.csv"), ["seed"])
C = pd.DataFrame(rows)
C.to_csv(O3 / "R3_compare.csv", index=False)
res = C[C.get("kind", pd.Series("", index=C.index)).fillna("") == ""]
summ = []
for mdl, g in res.groupby("model"):
    summ.append(dict(model=mdl, files=g.file.nunique(), numeric_columns=int(g.max_abs_diff.notna().sum()), max_abs_diff=float(g.max_abs_diff.max()),
                     nan_mismatch=int(g.get("nan_mismatch", pd.Series(0)).fillna(0).sum()), text_mismatch=int(g.get("text_mismatch", pd.Series(0)).fillna(0).sum()),
                     problems=int(g.get("status", pd.Series(np.nan, index=g.index)).notna().sum()),
                     timing_columns_excluded=", ".join(sorted(set(C[(C.model == mdl) & (C.get("kind").fillna("") != "")].column)))))
SM = pd.DataFrame(summ)
SM.to_csv(O3 / "R3_summary.csv", index=False)
pd.set_option("display.width", 250)
print(SM.to_string(index=False))
nz = res[(res.max_abs_diff > 0) | (res.get("text_mismatch", 0) > 0) | res.get("status", pd.Series(np.nan, index=res.index)).notna()]
print(nz.head(40).to_string(index=False))
