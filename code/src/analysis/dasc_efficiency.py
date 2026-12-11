"""DASC report, P5: efficiency of every student and of the teachers. Parameters and MACs per input day are computed from the architectures
(torch for the networks; counts of free / total parameters for the structured models); training time per run from the saved per-seed rows /
job accounting; inference time per glacier-year measured here on the login node (1 thread); memory = peak RSS measured here for one run;
today's CPU core-h and GPU-h from sacct (allocated); COSIPY cost per glacier-year from its run logs (workers = 1); TropSEB from its GPU and CPU
timings of today. Writes dasc/efficiency.csv and dasc/efficiency_today.csv."""
from p2paths import GIA, V8DIR  # noqa: F401  (configs/paths.yaml)
import glob
import re
import resource
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import student_oerlemans_core as so  # noqa: E402

O = Path(GIA + "/model_v8_dev/m2/seb")
OUT = O / "dasc"
torch.set_num_threads(1)


class LSTM(torch.nn.Module):
    def __init__(s, nf, h=32):
        super().__init__()
        s.l = torch.nn.LSTM(nf, h, 1, batch_first=True)
        s.o = torch.nn.Linear(h, 1)


def nparams(m):
    return int(sum(p.numel() for p in m.parameters()))


def lstm_macs(nf, h, L):            # per predicted day: L steps x 4 gates x h x (nf + h), plus the output layer
    return L * 4 * h * (nf + h) + h


rows = []
ml1 = LSTM(2)
ml2 = torch.nn.Sequential(torch.nn.Linear(8, 32), torch.nn.ReLU(), torch.nn.Linear(32, 32), torch.nn.ReLU(), torch.nn.Linear(32, 1))
mlm = LSTM(17)
fnet = LSTM(11)
fnet.o = torch.nn.Linear(32, 4)


def med_sec(d, model):
    fs = glob.glob(str(O / d / "rows" / f"*_{model}_main*.csv"))
    if not fs:
        return np.nan, np.nan
    a = pd.concat([pd.read_csv(f) for f in fs])
    return float(a.sec.median()), float(a.sec.sum() / 3600)


s1, h1 = med_sec("ml_student_stop15n", "ML1")
s2, h2 = med_sec("ml_student_stop15n", "ML2")
mm = pd.concat([pd.read_csv(f) for f in glob.glob(str(O / "ml_multi_e200" / "fold_*.csv"))]) if glob.glob(str(O / "ml_multi_e200" / "fold_*.csv")) else pd.DataFrame(dict(sec=[np.nan]))
fj = [pd.read_json(f, typ="series") for f in glob.glob(str(O / "forcingnet" / "*_summary.json"))]
fsec = float(np.median([x["seconds"] for x in fj])) if fj else np.nan
rows += [dict(model="ML1 (LSTM, glacier-wide T and P)", n_params=nparams(ml1), MACs_per_input_day=lstm_macs(2, 32, 365) / 1.0, note_MACs="per predicted day (365-step window)",
              train_s_per_run_median=s1, train_core_h_total_84x10=h1, device="CPU, 1 core"),
         dict(model="ML2 (dense, Bolibar features)", n_params=nparams(ml2), MACs_per_input_day=8 * 32 + 32 * 32 + 32, train_s_per_run_median=s2, train_core_h_total_84x10=h2, device="CPU, 1 core"),
         dict(model="ML1 multi-glacier (LOGO)", n_params=nparams(mlm), MACs_per_input_day=lstm_macs(17, 32, 365), train_s_per_run_median=float(mm.sec.median()),
              train_core_h_total_84x10=np.nan, device="GPU (H100), 70 runs in 20 min"),
         dict(model="ForcingNet (hourly, per glacier)", n_params=nparams(fnet), MACs_per_input_day=24 * (4 * 32 * (11 + 32)) + 24 * 4 * 32, note_MACs="24 hourly steps",
              train_s_per_run_median=fsec, device="GPU (H100)"),
         dict(model="DD", n_params=2, MACs_per_input_day=None, note_MACs="~6 flops per HRU-day", train_s_per_run_median=None, device="CPU grid search (401 x 361)"),
         dict(model="PDD", n_params=3, MACs_per_input_day=None, note_MACs="~15 flops per HRU-day", device="CPU grid search (13 x 16 x 21)"),
         dict(model="Oerlemans annual (main)", n_params=9, n_free_params="4 (5 where alpha_ice is free)", note_MACs="~40 flops per HRU-day", device="CPU, LHS 2000 sets x 10 starts"),
         dict(model="Oerlemans albedo_free / LUPI L2 / L2_annual", n_params=9, n_free_params="9", device="CPU, LHS 4000 sets x 10 starts"),
         dict(model="LUPI L1", n_params=9, n_free_params="4-5", device="CPU, LHS 2000 sets x 10 starts")]
# inference per glacier-year (measured)
D = so.forcing("ZON")
days, T, R, sw, w, ws = D
yrs = len(days) / 365.25
th = {k: np.array([v]) for k, v in dict(pf=1.0, c0=-50.0, c1=15.0, tau=0.6, a_fresh=0.79, d_star=0.0064, a_firn=0.694, t_star=8.72, a_ice=0.263).items()}
so.FIX = dict(T50_T2=2.42, T50_T2_scale=0.91)
t0 = time.time()
so.simulate(days, T, R, sw, w, th)
t_oer = (time.time() - t0) / yrs
x = torch.randn(1, len(days) + 364, 2)
t0 = time.time()
with torch.no_grad():
    w_ = x.unfold(1, 365, 1).permute(0, 1, 3, 2).reshape(-1, 365, 2)
    for a in range(0, len(w_), 1024):
        ml1.o(ml1.l(w_[a:a + 1024])[0][:, -1])
t_ml1 = (time.time() - t0) / yrs
t0 = time.time()
with torch.no_grad():
    ml2(torch.randn(len(days), 8))
t_ml2 = (time.time() - t0) / yrs
peak_gb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
for r in rows:
    if r["model"].startswith("ML1 ("):
        r["inference_s_per_glacier_year"] = t_ml1
    elif r["model"].startswith("ML2"):
        r["inference_s_per_glacier_year"] = t_ml2
    elif r["model"].startswith(("Oerlemans", "LUPI")):
        r["inference_s_per_glacier_year"] = t_oer
    r["peak_memory_GB_this_measure"] = peak_gb
# teachers
cl = Path(GIA + "/hru_ext_v1/runs_t2/ZON/m0793_control/cosipy.log").read_text()
mins = float(re.search(r"Total run duration:\s+(\d+) minutes ([\d.]+) seconds", cl).group(1)) + float(re.search(r"Total run duration:\s+(\d+) minutes ([\d.]+) seconds", cl).group(2)) / 60
pl = Path(GIA + "/benchmark_v8/runs/ZON/control/m0915/cosipy.log").read_text()
ptm = re.search(r"Total run duration:\s+(\d+) minutes ([\d.]+) seconds", pl)
pmin = float(ptm.group(1)) + float(ptm.group(2)) / 60 if ptm else np.nan
rows += [dict(model="COSIPY teacher (HRU, 1 worker)", n_params="9 calibrated (of the constants)", cost_per_glacier_year=f"{mins / 22.0:.2f} core-min (ZON, 56 HRU, hourly; log: {mins:.1f} min for 22 yr)", device="CPU, 1 core"),
         dict(model="COSIPY teacher (AWS point, 1 worker)", cost_per_glacier_year=f"{pmin * 60 / 22.0:.1f} core-s per point-year (log: {pmin:.2f} min for 22 yr)", device="CPU, 1 core"),
         dict(model="TropSEB (HRU, 500 m column)", n_params="11 LHS (10 free in gate ii)", cost_per_glacier_year="GPU: 0.18-0.20 s per hourly step for 1.5-2.9e5 columns -> ~0.3 GPU-s per ZON glacier-year (56 HRU); "
              "CPU: 0.029 s per step for 280 columns on 1 core -> ~52 core-s per ZON glacier-year", device="GPU H100 / CPU")]
E = pd.DataFrame(rows)
E.to_csv(OUT / "efficiency.csv", index=False)
q = subprocess.run("sacct -u $USER -S 2026-12-10T00:00 -E now -X -n -P -o JobID,JobName,Partition,AllocCPUS,ElapsedRaw", shell=True, capture_output=True, text=True).stdout
A = pd.DataFrame([l.split("|") for l in q.strip().splitlines()], columns=["job", "name", "partition", "cpus", "elapsed_s"])
A["cpus"], A["elapsed_s"] = A.cpus.astype(int), A.elapsed_s.astype(float)
A["core_h"] = np.where(A.partition == "gpu", 0, A.cpus * A.elapsed_s / 3600)
A["gpu_h"] = np.where(A.partition == "gpu", A.elapsed_s / 3600, 0)
A.to_csv(OUT / "efficiency_today_jobs.csv", index=False)
pd.DataFrame([dict(date="2026-12-10", CPU_core_h_allocated=A.core_h.sum(), GPU_h=A.gpu_h.sum(), n_jobs=len(A),
                   note="allocated core-hours (whole-node jobs count 64 cores even when partly idle); from sacct")]).to_csv(OUT / "efficiency_today.csv", index=False)
pd.set_option("display.width", 250)
print(E.to_string(index=False))
print("today: core-h", round(A.core_h.sum(), 1), "GPU-h", round(A.gpu_h.sum(), 2))
