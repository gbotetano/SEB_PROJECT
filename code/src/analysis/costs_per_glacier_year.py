"""Block C (Gianella 10-dic, report only, nothing run): wall time and resource per glacier-year, per model and glacier, from logs / stored files.
Columns: model, glacier, resource (CPU/GPU, cores), seconds_per_glacier_year, n (logs or runs used), source, note.
 - COSIPY HRU, one member: hru_ext_v1/runs_t2*/<CODE>/m*_{control,T+2}/cosipy.log ("Total run duration", "Integration from .. to ..", workers).
 - COSIPY 2D, one member: benchmark_v8/runs/<CODE>/<case>/m*/cosipy.log (same fields).
 - TropSEB CPU: seb/pfisica_cpu/logs_hru_<CODE>_pfisica_*.txt ("all done in", "saved after N hours", "columns"): per member = s x H / columns.
 - TropSEB GPU: tropseb/out/hru_Afin/<CODE>.npz (seconds at save of a single GPU process with the 7 glaciers x 600 members).
 - LSTM (ML1) and dense (ML2) training: ml_student_stop15n/rows sec (P0b) per run / years of training data; inference: dasc/efficiency.csv (ZON).
 - ForcingNet training: forcingnet_hist*/<CODE>_seed*_summary.json seconds / train years (splits_v8 train days); inference: not measured."""
import glob
import json
import re
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p2paths import GIA, OUT, V8DIR  # noqa: E402

G = Path(GIA)
O = Path(OUT)
CODES = ["ZON", "AG", "SG", "YAN", "QQG", "QIC", "ANT"]
SPL = pd.read_csv(Path(V8DIR) / "data" / "forzante_v8" / "splits_v8.csv")
rows = []


def cosipy_log(f):
    t = Path(f).read_text(errors="ignore")
    m = re.search(r"Total run duration:\s*(?:(\d+) hours?\s*)?(?:(\d+) minutes?\s*)?([\d.]+) seconds", t)
    i = re.search(r"Integration from (\S+) to (\S+)", t)
    w = re.search(r"workers=(\d+), threads=(\d+)", t)
    if not (m and i):
        return None
    sec = int(m.group(1) or 0) * 3600 + int(m.group(2) or 0) * 60 + float(m.group(3))
    yrs = (pd.Timestamp(i.group(2)) - pd.Timestamp(i.group(1))).total_seconds() / 3600 / 8766
    return sec, yrs, int(w.group(1)) * int(w.group(2)) if w else 1


for kind, pat in (("COSIPY HRU (one member)", str(G / "hru_ext_v1" / "runs_t2*" / "{c}" / "m*" / "cosipy.log")),
                  ("COSIPY point at the AWS (one member; logs say 'Glacier gridpoints: 1')", str(G / "benchmark_v8" / "runs" / "{c}" / "*" / "m*" / "cosipy.log"))):
    for c in CODES:
        v = [x for x in (cosipy_log(f) for f in glob.glob(pat.format(c=c))) if x]
        if not v:
            rows.append(dict(model=kind, glacier=c, resource="CPU", seconds_per_glacier_year=np.nan, n=0, source=pat.format(c=c), note="no log found"))
            continue
        spg = [s / y * k for s, y, k in v]
        rows.append(dict(model=kind, glacier=c, resource=f"CPU, {int(np.median([k for _, _, k in v]))} core(s) (dask workers x threads)",
                         seconds_per_glacier_year=float(np.median(spg)), n=len(v), source=pat.format(c=c).replace(str(G) + "/", ""),
                         note=f"median over logs; core-s per glacier-year; range {min(spg):.0f}-{max(spg):.0f}"))
rows.append(dict(model="COSIPY 2D (one member, 50 m cells)", glacier="all", resource="CPU", seconds_per_glacier_year=np.nan, n=0,
                 source="searched: hru_v1, hru_ext_v1, benchmark_v8/runs*, cosipy_hpc_v8/runs (only HRU or point logs)", note="no 2D run log found: not reported"))
for c in CODES:
    fs = glob.glob(str(O / "pfisica_cpu" / f"logs_hru_{c}_pfisica_[0-9]*.txt"))
    v = []
    for f in fs:
        t = Path(f).read_text(errors="ignore")
        a = re.search(r"all done in (\d+) s", t)
        h = re.search(r"saved after (\d+) hours", t)
        col = re.findall(r"s/step, (\d+) columns", t)
        hh = re.search(r"(\d+) cases x (\d+) = \d+ columns", t)
        if a and h and col:
            H = int(hh.group(2)) if hh else None
            ncol = int(col[0])
            nmem = ncol / H if H else np.nan
            v.append(float(a.group(1)) / (int(h.group(1)) / 8766) / nmem)
    rows.append(dict(model="TropSEB HRU CPU (one member)", glacier=c, resource="CPU, 1 core", seconds_per_glacier_year=float(np.median(v)) if v else np.nan, n=len(v),
                     source=f"model_v8_dev/m2/seb/pfisica_cpu/logs_hru_{c}_pfisica_*.txt", note="P fisica blocks; all done in / years / members per block"))
for c in CODES:
    z = np.load(G / "model_v8_dev" / "m2" / "tropseb" / "out" / "hru_Afin" / f"{c}.npz")
    yrs = float(z["n_hours"]) / 8766
    rows.append(dict(model="TropSEB HRU GPU (600 members at once)", glacier=c, resource="GPU, 1 H100", seconds_per_glacier_year=float(z["seconds"]) / yrs, n=1,
                     source=f"model_v8_dev/m2/tropseb/out/hru_Afin/{c}.npz", note="wall seconds of ONE process with the 7 glaciers together (latency-bound, per glacier-year of this glacier); per member: divide by 600"))
R = pd.concat([pd.read_csv(f) for f in glob.glob(str(O / "ml_student_stop15n" / "rows" / "*.csv"))])
E = pd.read_csv(O / "dasc" / "efficiency.csv").set_index("model")
for net, lab, em in (("ML1", "LSTM (ML1, P0b)", "ML1 (LSTM, glacier-wide T and P)"), ("ML2", "Dense (ML2, P0b)", "ML2 (dense, Bolibar features)")):
    for c in CODES:
        g = R[(R.model == net) & (R.code == c)]
        rows.append(dict(model=f"{lab} training (one seed)", glacier=c, resource="CPU, 1 core (AMD EPYC 9334)",
                         seconds_per_glacier_year=float((g.sec / (g.n_train_days / 365.25)).median()), n=len(g),
                         source="model_v8_dev/m2/seb/ml_student_stop15n/rows (sec)", note="per glacier-year of training data"))
    rows.append(dict(model=f"{lab} inference", glacier="ZON (measured)", resource="CPU, 1 thread", seconds_per_glacier_year=float(E.loc[em, "inference_s_per_glacier_year"]),
                     n=1, source="model_v8_dev/m2/seb/dasc/efficiency.csv", note="measured on the login node"))
for c in CODES:
    fs = glob.glob(str(O / "forcingnet_hist" / f"{c}_seed*_summary.json")) + glob.glob(str(O / "forcingnet_hist_s15" / f"{c}_seed*_summary.json"))
    if not fs:
        rows.append(dict(model="ForcingNet training (one seed)", glacier=c, resource="GPU, 1 H100", seconds_per_glacier_year=np.nan, n=0, source="-", note="no station (YAN)"))
        continue
    tr = SPL[(SPL.code == c) & (SPL.split == "train")].n_days.sum() / 365.25
    s = [json.loads(Path(f).read_text())["seconds"] for f in fs]
    rows.append(dict(model="ForcingNet training (one seed)", glacier=c, resource="GPU, 1 H100", seconds_per_glacier_year=float(np.median(s)) / tr, n=len(s),
                     source="model_v8_dev/m2/seb/forcingnet_hist*/<CODE>_seed*_summary.json (seconds)", note="per glacier-year of train data"))
rows.append(dict(model="ForcingNet inference", glacier="all", resource="-", seconds_per_glacier_year=np.nan, n=0, source="-", note="not measured"))
C = pd.DataFrame(rows)
(O / "p2_final" / "C").mkdir(parents=True, exist_ok=True)
C.to_csv(O / "p2_final" / "C" / "costs_per_glacier_year.csv", index=False)
pd.set_option("display.width", 250)
pd.set_option("display.max_colwidth", 60)
print(C[["model", "glacier", "resource", "seconds_per_glacier_year", "n"]].to_string(index=False))
