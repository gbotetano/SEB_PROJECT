"""DASC M2 complement to dasc/efficiency.csv (not overwritten): calibration / training time per run and memory per job, from sacct of the
jobs that produced the outputs (Elapsed x AllocCPUS / number of fitted runs in the output file) - nothing re-run. MaxRSS of the batch step is
the cgroup peak of the whole job (all parallel processes); per-process = MaxRSS / parallel processes where the job ran one process per core.
Writes dasc/M2_efficiency_calib_memory.csv."""
from p2paths import GIA  # noqa: F401
import subprocess
from pathlib import Path
import pandas as pd

O = Path(GIA + "/model_v8_dev/m2/seb")


def sacct(j):
    out = subprocess.run(["sacct", "-n", "-P", "-j", str(j), "-o", "JobID,Elapsed,AllocCPUS,MaxRSS,AllocTRES"], capture_output=True, text=True).stdout.splitlines()
    rec = {}
    for ln in out:
        jid, el, nc, rss, tres = ln.split("|")
        if jid == str(j):
            h, m, s = ([0] + [int(x) for x in el.replace("-", ":").split(":")])[-3:]
            rec.update(elapsed_s=h * 3600 + m * 60 + s, cpus=int(nc), gpu="gres/gpu" in tres)
        if jid.endswith(".batch") and rss:
            rec["maxrss_GB"] = float(rss.rstrip("K")) / 1e6 if rss.endswith("K") else float(rss.rstrip("M")) / 1e3
    return rec


def nrows(f, q=None):
    d = pd.read_csv(f)
    return len(d.query(q)) if q else len(d)


JOBS = [("DD + PDD (+ DD free) grid search, per COSIPY member", 1585287, nrows(O / "p0" / "ti_teacher_dSMB.csv", "teacher == 'COSIPY'"), 4, "p0/ti_teacher_dSMB.csv (COSIPY rows)"),
        ("Oerlemans main + albedo_free, 1 start (LHS 2000 / 4000 sets), per member x teacher x variant", 1585383, nrows(O / "student" / "student_oerlemans_dSMB.csv"), 4, "student/student_oerlemans_dSMB.csv"),
        ("LUPI L1 / L2 / L2_annual, 1 start, per member x fit", 1585389, nrows(O / "lupi" / "lupi_members.csv"), 4, "lupi/lupi_members.csv"),
        ("ML1 + ML2, P0b (stop15n, max 300 epochs), per member x seed x network (4 nodes)", "1585508,1585509,1585510,1585511", None, 64, "ml_student_stop15n/rows"),
        ("ML1 multi-glacier LOGO (GPU)", 1585491, None, 1, "ml_multi_e200"),
        ("ForcingNet with history, 6 glaciers x 5 seeds (GPU)", 1585512, 30, 1, "forcingnet_hist"),
        ("TropSEB HRU, gate (i) run A, 600 members x 7 glaciers control + points (GPU)", 1583959, None, 1, "tropseb/out/gate_A"),
        ("TropSEB HRU P fisica +2, AG ANT 20+32 cases (CPU 20)", 1585497, 52, 20, "seb/pfisica_T2")]
rows = []
for name, j, n, par, src in JOBS:
    if isinstance(j, str):
        recs = [sacct(x) for x in j.split(",")]
        r = dict(elapsed_s=max(x["elapsed_s"] for x in recs), cpus=sum(x["cpus"] for x in recs), gpu=False, maxrss_GB=max(x.get("maxrss_GB", 0) for x in recs))
        n = sum(len(pd.read_csv(f)) for f in (O / "ml_student_stop15n" / "rows").glob("*.csv")) if n is None else n
        core_s = sum(x["elapsed_s"] * x["cpus"] for x in recs)
    else:
        r = sacct(j)
        core_s = r["elapsed_s"] * r["cpus"]
    rows.append(dict(item=name, jobs=str(j), elapsed_s=r["elapsed_s"], alloc_cpus=r["cpus"], gpu=r["gpu"], n_runs=n,
                     alloc_core_s_per_run=(core_s / n) if n and not r["gpu"] else None, gpu_s_per_run=(r["elapsed_s"] / n) if n and r["gpu"] else None,
                     maxrss_job_GB=r.get("maxrss_GB"), parallel_processes=par, maxrss_per_process_GB=(r.get("maxrss_GB") or 0) / par, source_rows=src))
D = pd.DataFrame(rows)
D.to_csv(O / "dasc" / "M2_efficiency_calib_memory.csv", index=False)
pd.set_option("display.width", 250)
print(D.drop(columns=["source_rows"]).round(3).to_string(index=False))
