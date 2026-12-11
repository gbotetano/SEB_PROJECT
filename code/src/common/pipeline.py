"""SEB_PROJECT pipeline: the functions the stage notebooks (notebooks/seb/01..10) call. No experiment logic here: the logic lives in the scripts
of src/ (one per experiment), run with the configs of configs/ (seeds: configs/seeds.yaml; machine paths: configs/paths.yaml).

Two modes per stage:
 - check (default; runs anywhere): reads the delivered result tables from results/seb/ (in the repository), verifies their md5 against
   results/seb/MD5SUMS.txt and, when the outputs directory of configs/paths.yaml is reachable, that each copy is byte-identical to its source.
 - recompute (flag RECOMPUTE=True in the notebook; needs the cluster, the data and the COSIPY runs): re-executes the scripts of the stage with
   their configs. CPU analyses run in the notebook process; model runs are submitted to SLURM (slurm/*.sbatch) and their job ids
   returned. They write into the outputs directory (same files: the runs are deterministic, R3); then check() compares md5 again.
"""
import hashlib
import os
import subprocess
import sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p2paths import OUT, REPO  # noqa: E402
from p2config import load_yaml, seeds  # noqa: E402

RES = Path(REPO) / "results" / "seb"
SEL = load_yaml(Path(REPO) / "configs" / "r3.yaml")["members"]      # selected COSIPY member per glacier (report)
CODES = ["ZON", "AG", "SG", "YAN", "QQG", "QIC", "ANT"]


def _md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def files():
    """results/seb/FILES.csv: every exported file, its source in the outputs directory and md5."""
    return pd.read_csv(RES / "FILES.csv")


def load(rel, **kw):
    """A delivered table, by its path inside results/seb/ (e.g. 'tables/P3_test_summary.csv')."""
    return pd.read_csv(RES / rel, **kw)


def check(prefixes):
    """md5 of the delivered copies (results/seb) vs MD5SUMS.txt and, if reachable, vs their source in the outputs directory."""
    F = files()
    F = F[F.file.str.startswith(tuple(prefixes))].copy()
    F["md5_repo_ok"] = [_md5(RES / f) == m for f, m in zip(F.file, F.md5)]
    src_ok = []
    for s, m in zip(F.source, F.md5):
        from p2paths import V8DIR
        p = Path(V8DIR) / s[len("${cosipy_v8}/"):] if s.startswith("${cosipy_v8}/") else Path(OUT) / s
        src_ok.append(_md5(p) == m if p.exists() else None)
    F["md5_source_ok"] = src_ok
    return F[["file", "source", "md5", "md5_repo_ok", "md5_source_ok"]]


def check_summary(prefixes):
    C = check(prefixes)
    return pd.DataFrame([dict(files=len(C), md5_repo_ok=int(C.md5_repo_ok.sum()), source_reachable=int(C.md5_source_ok.notna().sum()),
                              md5_source_ok=int((C.md5_source_ok == True).sum()))])  # noqa: E712


def sh(cmd, env=None):
    """Runs a command from the repository root; returns (exit code, last lines of the output)."""
    e = dict(os.environ, **(env or {}))
    r = subprocess.run(cmd, shell=True, cwd=REPO, capture_output=True, text=True, env=e)
    return r.returncode, (r.stdout[-4000:] + r.stderr[-2000:])


def submit(args):
    """sbatch from the repository root; returns the job id."""
    rc, out = sh(f"sbatch --parsable {args}")
    if rc:
        raise RuntimeError(out)
    return out.strip().split(";")[0]


def _tasks(name, lines):
    p = Path(OUT) / "recompute" / f"{name}.txt"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(lines) + "\n")
    return p


def members():
    """The 84 accepted COSIPY members (teacher)."""
    import glob  # noqa: F401
    from p2paths import GIA
    return pd.read_csv(GIA + "/benchmark_v8/results/cosipy_hru_T2_members_v21.csv")[["code", "member"]]


# ---------------------------------------------------------------- stage 01: data and splits
def data_overview():
    """Splits (train / val / test periods per glacier), forcing windows and HRU counts. Reads the v8 data when reachable; otherwise the copies
    of these metadata tables in results/seb/inputs_meta/. No observation values are shown."""
    from p2paths import V8DIR, GIA
    sp = Path(V8DIR) / "data" / "forzante_v8" / "splits_v8.csv"
    out = {}
    out["splits"] = pd.read_csv(sp) if sp.exists() else load("inputs_meta/splits_v8.csv")
    w = Path(V8DIR) / "results" / "v8_forcing_windows.csv"
    out["windows"] = pd.read_csv(w) if w.exists() else load("inputs_meta/v8_forcing_windows.csv")
    rows = []
    for c in CODES:
        a = Path(GIA) / "hru_v1" / "hru" / f"{c}_hru_attributes.csv"
        if a.exists():
            d = pd.read_csv(a)
            rows.append(dict(code=c, n_hru=len(d), area_km2=round(d.area_km2.sum(), 3), elev_min=d.elev_min.min(), elev_max=d.elev_max.max()))
    out["hru"] = pd.DataFrame(rows)
    t = load("tables/teacher_dSMB_harmonized.csv")
    out["members_per_glacier"] = t.groupby("code").member.nunique().rename("accepted COSIPY members").reset_index()
    out["seeds"] = pd.DataFrame([dict(key=k, value=str(v)) for k, v in seeds().items()])
    return out


# ---------------------------------------------------------------- stage 02: teacher (COSIPY)
def teacher_tables():
    return {"teacher_dSMB_harmonized": load("tables/teacher_dSMB_harmonized.csv")}


def teacher_recompute():
    """Recomputes the harmonized teacher dSMB(+2) from the saved COSIPY HRU runs (hru_ext_v1/runs_t2*, NetCDF). The COSIPY runs themselves
    (release 2.0.3, 84 members, control and +2 K) are those of benchmark_v8 and are not re-run here."""
    return sh("python -u src/teacher_dSMB_harmonized.py")


# ---------------------------------------------------------------- stage 03: DD / PDD
def dd_tables():
    return {"ti_teacher_dSMB": load("tables/ti_teacher_dSMB.csv")}


def dd_recompute():
    return submit("-J p0_ti -c 4 --mem=32G -t 01:30:00 slurm/cpu_py.sbatch src/ti_teacher.py")


# ---------------------------------------------------------------- stage 04 / 05: structured students and LUPI (10 LHS starts)
def structured_tables():
    return {"multistart_members_best": load("tables/multistart_members_best.csv"), "multistart_criteria": load("tables/multistart_criteria.csv"),
            "multistart_dSMB_distribution_v2_harmonized": load("tables/multistart_dSMB_distribution_v2_harmonized.csv")}


def per_start(kind="student"):
    """Per-start fits (all members) of the structured students: kind 'student' (Oerlemans main / albedo_free), 'lupi' (L1 / L2 / L2_annual)."""
    fn = {"student": "student_oerlemans_dSMB.csv", "lupi": "lupi_members.csv"}[kind]
    out = []
    for s in seeds()["structured_starts"]:
        p = RES / "per_seed" / "structured" / f"s{s}" / kind / fn
        if p.exists():
            out.append(pd.read_csv(p).assign(start=s))
    return pd.concat(out, ignore_index=True)


def structured_recompute(kind="student"):
    """kind 'student' (student_oerlemans.py) or 'lupi' (lupi.py): start 1 with 4 cores (cpu_cmd) and starts 2-10 as 1-core tasks (cpu_tasks)."""
    S = seeds()["structured_starts"]
    scr, cfg = {"student": ("student_oerlemans.py", ["configs/student_oerlemans.yaml"] + [f"configs/multistart/student_oerlemans_s{s}.yaml" for s in S[1:]]),
                "lupi": ("lupi.py", ["configs/lupi.yaml"] + [f"configs/multistart/lupi_s{s}.yaml" for s in S[1:]])}[kind]
    j1 = submit(f'-J rc_{kind}1 -c 4 --mem=32G slurm/cpu_cmd.sbatch "python -u src/{scr} {cfg[0]}"')
    t = _tasks(f"{kind}_starts", [f"python -u src/{scr} {c}" for c in cfg[1:]])
    j2 = submit(f"-J rc_{kind}9 -t 01:00:00 slurm/cpu_tasks.sbatch {t}")
    return j1, j2


def structured_summarize():
    """After the 10 starts: best of 10 per member and the start distributions (multistart_compare.py, rigor_stats.py with the harmonized teacher)."""
    return [sh("python -u src/multistart_compare.py"), sh("python -u src/rigor_stats.py", env={"HARMONIZED": "1"})]


def lupi_tables():
    return {"lupi_vs_annual_by_glacier": load("tables/lupi_vs_annual_by_glacier.csv"), "lupi_vs_annual_paired": load("tables/lupi_vs_annual_paired.csv")}


def lupi_phase_recompute():
    """LUPI variants (teacher phase / physical c1): lupi_phase.py per glacier and start (1-core tasks)."""
    S = seeds()["structured_starts"]
    from p2paths import OUT as O
    lines = []
    for k, s in enumerate(S):
        cfg = "configs/lupi.yaml" if k == 0 else f"configs/multistart/lupi_s{s}.yaml"
        for c in CODES:
            lines.append(f"python -u src/lupi_phase.py {cfg} {c} {O}/c1_phys/c1_phys.csv")
    return submit(f"-J rc_lphase -t 01:30:00 slurm/cpu_tasks.sbatch {_tasks('lupi_phase', lines)}")


def lupi_summarize():
    return [sh("python -u src/lupi_vs_annual.py")]


# ---------------------------------------------------------------- stage 06: networks
def ml_tables():
    return {"P0_P0b_by_glacier": load("tables/P0_P0b_by_glacier.csv"), "P0_P0b_summary": load("tables/P0_P0b_summary.csv")}


def curves(model=None):
    """Per-epoch curves (P1): model, code, member, seed, epoch, loss_train, loss_stop, loss_val, best_epoch (ML1 / ML2 selected members,
    seeds of configs/seeds.yaml curves_shown; ForcingNet seeds 20261210-14) plus the ForcingNet seeds 20261215-19."""
    C = load("tables/P1_curves_long.csv")
    extra = [pd.read_csv(p) for p in sorted((RES / "per_seed" / "forcingnet_curves").glob("s15_*_hist.csv"))]
    if extra:
        C = pd.concat([C, pd.concat(extra)[C.columns]], ignore_index=True)
    return C if model is None else C[C.model == model]


def curves_summary():
    C = curves()
    C = C.sort_values(["model", "code", "member", "seed", "epoch"])
    g = C.groupby(["model", "code", "member", "seed"])
    out = g.agg(epochs=("epoch", "max"), best_epoch=("best_epoch", "first"), loss_train_last=("loss_train", "last"), loss_stop_min=("loss_stop", "min")).reset_index()
    at_best = C[C.epoch == C.best_epoch].set_index(["model", "code", "member", "seed"]).loss_val.rename("loss_val_at_best_epoch")
    return out.join(at_best, on=["model", "code", "member", "seed"])


def ml_recompute():
    """ML1 / ML2, final (default) configuration, 10 seeds x 84 members (P0b): 1-core tasks on 4 nodes."""
    S = ",".join(map(str, seeds()["ml_reported"]))
    lines = [f"ML_STOP=train15n ML_FULL=1 ML_HIST=1 ML_OUT={OUT}/ml_student_stop15n ML_SEEDS={S} python -u src/ml_student_v3.py {r.code} {r.member} {net} main 300"
             for net in ("ML1", "ML2") for r in members().itertuples()]
    return [submit(f"-J rc_ml{k} -t 01:00:00 slurm/cpu_tasks.sbatch {_tasks(f'ml_p0b_node{k}', lines[k::4])}") for k in range(4)]


def forcingnet_recompute():
    """ForcingNet with per-epoch history, 10 seeds (two GPU jobs, one process on the GPU at a time)."""
    return [submit(f"--export=ALL,FN_OUT={OUT}/forcingnet_hist slurm/gpu_forcingnet_b.sbatch"),
            submit(f"--export=ALL,FN_OUT={OUT}/forcingnet_hist_s15 slurm/gpu_forcingnet_c.sbatch")]


def ml_summarize():
    return [sh("python -u src/dasc_summary.py")]


# ---------------------------------------------------------------- stage 07: P6 search and R0b
def hpo_tables():
    return {"P6_table_24_plus_4": load("hpo/r0b/P6_table_24_plus_4.csv"), "R0b_reeval": load("hpo/r0b/R0b_reeval.csv"),
            "R0_final_vs_candidates": load("hpo/r0b/R0_final_vs_candidates.csv"), "R0_timeline": load("hpo/r0b/R0_timeline.csv"),
            "P6_provenance_checks": load("hpo/p6/P6_provenance_checks.csv")}


def hpo_recompute():
    """P6 search (GPU, 24 configurations x 2 networks x 7 members, 1 seed) and the R0b re-evaluation (CPU, 10 seeds, val only)."""
    j1 = submit("slurm/gpu_hpo.sbatch")
    C = load_yaml(Path(REPO) / "configs" / "dasc_hpo_r0b2.yaml")
    S = C["seeds"]
    lines = []
    for net, cs in C["candidates"].items():
        for lab, h in cs.items():
            for code, m in C["members"].items():
                for grp, suf in ((S[:5], ""), (S[5:], "_s15")):
                    lines.append(f"ML_STOP=train15n ML_SEEDS={','.join(map(str, grp))} ML_OUT={OUT}/dasc_hpo_r0b/{net}_{lab}{suf} ML_HIDDEN={h['hidden']} "
                                 f"ML_LAYERS={h['layers']} ML_LR={h['lr']} ML_DROPOUT={h['dropout']} ML_WD={h['weight_decay']} ML_SEQ={h.get('seq', 365)} "
                                 f"python -u src/ml_student_v3.py {code} {m} {net} main 300")
    j2 = submit(f"-J rc_r0b -t 01:30:00 --dependency=afterok:{j1} slurm/cpu_tasks.sbatch {_tasks('r0b', lines)}")
    return j1, j2


def hpo_summarize():
    return [sh("python -u src/dasc_hpo_select.py select"), sh("python -u src/dasc_hpo_r0b.py"), sh("python -u src/dasc_hpo_compare.py"),
            sh("python -u src/dasc_hpo_provenance.py")]


# ---------------------------------------------------------------- stage 08: evaluation (val, test, bootstrap)
def eval_tables():
    return {"scorecard_v2_harmonized": load("tables/students_scorecard_v2_harmonized.csv"), "paired_differences": load("tables/paired_differences_v2_harmonized.csv"),
            "threshold_sensitivity": load("tables/threshold_sensitivity_v2_harmonized.csv"), "P3_test_summary": load("tables/P3_test_summary.csv"),
            "P3_test_obs": load("tables/P3_test_obs.csv"), "P4_baseline_obs": load("tables/P4_baseline_obs.csv")}


def eval_recompute():
    """Test metrics of the structured students / DD / PDD (dasc_test_structured.py) and the obs-calibrated baselines (dasc_baseline_obs.py),
    one 1-core task per glacier; then the summaries."""
    lines = [f"python -u src/dasc_test_structured.py {c}" for c in CODES] + [f"python -u src/dasc_baseline_obs.py {c}" for c in CODES]
    return submit(f"-J rc_eval -t 01:00:00 slurm/cpu_tasks.sbatch {_tasks('eval', lines)}")


def eval_summarize():
    return [sh("python -u src/students_scorecard.py", env={"HARMONIZED": "1"}), sh("python -u src/rigor_stats.py", env={"HARMONIZED": "1"}),
            sh("python -u src/dasc_summary.py")]


# ---------------------------------------------------------------- stage 09: maps per HRU, efficiency, series
def maps_tables(code="ZON"):
    out = {"M1_check": pd.concat([load(f"tables/M1_check_{c}.csv") for c in CODES], ignore_index=True)}
    if (RES / f"tables/M1_hru_smb_{code}.csv").exists():
        out[f"M1_hru_smb_{code}"] = load(f"tables/M1_hru_smb_{code}.csv")
    out["efficiency"] = load("tables/efficiency.csv")
    out["M2_efficiency_calib_memory"] = load("tables/M2_efficiency_calib_memory.csv")
    return out


def maps_recompute():
    return [sh(f"python -u src/dasc_maps.py {c}") for c in CODES] + [sh("python -u src/dasc_efficiency.py"), sh("python -u src/dasc_efficiency_m2.py")]


# ---------------------------------------------------------------- stage 10: tables and figures
def manifest():
    return (RES / "tables" / "MANIFEST_DASC.md").read_text()


def figures(names=None):
    """Regenerates the report figures from results/seb (scripts in src/figs/, one 'make fig_<name>' each)."""
    rc, out = sh("make -s list_figs")
    figs = [x for x in out.split() if x.startswith("fig_")]
    return [(f, *sh(f"make {f}")) for f in (names or figs)]


def r3():
    """Reproducibility check (R3): per model, max |difference| between from-scratch re-runs and the delivered CSVs."""
    return {"R3_summary": load("r3/R3_summary.csv"), "R3_compare": load("r3/R3_compare.csv")}
