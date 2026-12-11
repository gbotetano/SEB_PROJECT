"""Builds the 10 stage notebooks of SEB_PROJECT (notebooks/seb/01..10). Each notebook only calls functions of src/pipeline.py; the
logic is in the scripts of src/, settings and seeds in configs/, machine paths only in configs/paths.yaml.
Projectmill parameter RECOMPUTE (default False): False = check mode (delivered tables of results/seb + md5); True = re-executes the stage
(cluster: data, COSIPY runs and SLURM needed). Run: python src/make_stage_notebooks.py; execute: sbatch slurm/run_stage_notebooks.sbatch"""
from pathlib import Path
import nbformat as nbf

REPO = Path(__file__).resolve().parents[2]
NB = REPO / "notebooks" / "seb"
SETUP = '''import sys
from pathlib import Path
import pandas as pd
REPO = Path.cwd()
while not (REPO / "configs" / "paths.yaml").exists():
    REPO = REPO.parent
sys.path.insert(0, str(REPO / "src" / "seb"))
import pipeline as pl
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 60); pd.set_option("display.max_rows", 60)
print("commit", pl.sh("git rev-parse --short HEAD")[1].strip(), "| RECOMPUTE =", RECOMPUTE)'''
CHECK = '''chk = pl.check({prefixes})
print(pl.check_summary({prefixes}).to_string(index=False))
assert chk.md5_repo_ok.all(), chk[~chk.md5_repo_ok]
assert not (chk.md5_source_ok == False).any(), chk[chk.md5_source_ok == False]  # noqa: E712'''
STAGES = [
    ("01_data_splits", "Data and splits",
     "Train / val / test periods per glacier (splits_v8), forcing windows, HRUs (50 m band x 4 aspects), the 84 accepted COSIPY members and every "
     "seed (configs/seeds.yaml). Input data are NOT in the repository (README: sources, licences; YAN used with permission). No observation "
     "values are shown.",
     ["d = pl.data_overview()\nfor k, v in d.items():\n    print('==', k); display(v)"], ["inputs_meta/"], []),
    ("02_teacher", "Teacher (COSIPY HRU, 84 accepted members)",
     "Reads the saved COSIPY runs (control and +2 K; benchmark_v8, release 2.0.3) through the harmonized dSMB(+2) table (window: v8 start to "
     "the last val day). RECOMPUTE=True recomputes that table from the saved NetCDF runs (teacher_dSMB_harmonized.py, CPU, minutes); the "
     "COSIPY runs themselves are not re-run here.",
     ["t = pl.teacher_tables()['teacher_dSMB_harmonized']\ndisplay(t.groupby('code').dSMB_teacher_harmonized.describe().round(3))"],
     ["tables/teacher_dSMB_harmonized.csv"], ["print(pl.teacher_recompute())"]),
    ("03_dd_pdd", "Degree-day (DD) and PDD students",
     "Grid search calibrated on the teacher's annual glacier-wide MB (train years); out of sample on val (ti_teacher.py; CPU 4 cores, ~1.5 min).",
     ["t = pl.dd_tables()['ti_teacher_dSMB']\ndisplay(t[t.teacher == 'COSIPY'].groupby('code')[['dSMB_teacher', 'dSMB_DD', 'dSMB_PDD', 'DD_RMSE_val', 'PDD_RMSE_val']].median().round(3))"],
     ["tables/ti_teacher_dSMB.csv"], ["print('job', pl.dd_recompute())"]),
    ("04_structured_students", "Structured students (Oerlemans-type), LHS with 10 starts",
     "Oerlemans main (4-5 free parameters) and albedo_free (9), LHS of 2000 / 4000 sets per start, 10 starts (seeds 20261210-19 in "
     "configs/seeds.yaml and configs/multistart/), best of 10 by the train loss (student_oerlemans.py, multistart_compare.py).",
     ["for k, v in pl.structured_tables().items():\n    print('==', k); display(v.head(20))",
      "ps = pl.per_start('student')\ndisplay(ps.groupby(['start', 'variant']).size().unstack())"],
     ["tables/multistart_", "per_seed/structured/"], ["print(pl.structured_recompute('student'))", "# after the jobs: pl.structured_summarize()"]),
    ("05_lupi_variants", "LUPI (daily privileged information) and variants",
     "L1 (main, daily loss), L2 (albedo free, daily loss), L2_annual; teacher-phase and physical-c1 variants (lupi.py, lupi_phase.py), 10 starts; "
     "L2 vs L2_annual (lupi_vs_annual.py).",
     ["for k, v in pl.lupi_tables().items():\n    print('==', k); display(v)",
      "pl_ = pl.per_start('lupi')\ndisplay(pl_.groupby(['start', 'fit']).size().unstack())"],
     ["tables/lupi_vs_annual", "per_seed/structured/"], ["print(pl.structured_recompute('lupi'))", "print(pl.lupi_phase_recompute())",
                                                         "# after the jobs: pl.lupi_summarize()"]),
    ("06_networks", "Networks: ML1 (LSTM), ML2 (dense), ML1 multi-glacier, ForcingNet; per-epoch curves",
     "Default (final) configuration, stop set = last 15 % of the train days (14-day gap), max 300 epochs, 10 seeds x 84 members "
     "(ml_student_v3.py, CPU 1 core per run); ML1 multi-glacier LOGO (ml_multi.py, GPU); ForcingNet 10 seeds (forcingnet_v8b.py, GPU). Curves: "
     "loss_train, loss_stop (decides), loss_val (monitored only), best_epoch.",
     ["for k, v in pl.ml_tables().items():\n    print('==', k); display(v)",
      "cs = pl.curves_summary()\ndisplay(cs.groupby(['model', 'code']).agg(runs=('seed', 'size'), epochs=('epochs', 'median'), best_epoch=('best_epoch', 'median'), loss_stop_min=('loss_stop_min', 'median')).round(4))",
      "c = pl.curves('ML1')\ndisplay(c[(c.code == 'ZON') & (c.seed == c.seed.min())].head(40))"],
     ["tables/P0_P0b", "tables/P1_curves_long.csv", "per_seed/ml_p0b/", "per_seed/ml_multi/", "per_seed/forcingnet"],
     ["print(pl.ml_recompute())", "print(pl.forcingnet_recompute())", "# after the jobs: pl.ml_summarize()"]),
    ("07_search_P6_R0b", "Hyperparameter search P6 and R0b re-evaluation",
     "P6: 24 configurations per network drawn beforehand (configs/dasc_hpo.yaml), 1 seed, 7 selected members, chosen with VAL only. R0b: the 3 "
     "best + the default with 10 seeds (val only); a candidate replaces the default only if better by more than 1 between-seed sd "
     "(configs/dasc_hpo_r0b2.yaml). Result: the default stays for ML1 and ML2; test only for the final configuration.",
     ["for k, v in pl.hpo_tables().items():\n    print('==', k); display(v)"], ["hpo/"], ["print(pl.hpo_recompute())", "# after the jobs: pl.hpo_summarize()"]),
    ("08_evaluation", "Evaluation: val, test, bootstrap",
     "Scorecard of every student vs the teacher (harmonized dSMB(+2), equal weight per glacier and members pooled), paired hierarchical "
     "bootstrap (glaciers, then members; seed 20261210), threshold sensitivity, test metrics vs the teacher and vs observed MB (test opened "
     "2026-12-10 16:56:51; nothing refitted), obs-calibrated baselines without distillation.",
     ["for k, v in pl.eval_tables().items():\n    print('==', k); display(v.head(40))"],
     ["tables/students_scorecard", "tables/paired_differences", "tables/threshold_sensitivity", "tables/P3_", "tables/P4_", "tables/test_", "tables/baseline_obs_"],
     ["print(pl.eval_recompute())", "# after the jobs: pl.eval_summarize()"]),
    ("09_maps_efficiency_series", "Maps per HRU, efficiency, daily series",
     "SMB per HRU (control, +2 K) of the teacher and of DD / Oerlemans main / LUPI L2 (best of 10) for the selected member of each glacier; cell -> "
     "HRU map and contour; efficiency (parameters, MACs, time, memory, CPU / GPU hours); daily series (train / val / test labels). YAN daily "
     "series and cells are not in the public results (data used with permission).",
     ["m = pl.maps_tables('ZON')\nfor k, v in m.items():\n    print('==', k); display(v.head(30))",
      "s = pl.load('tables/P2_series_ZON.csv')\ndisplay(s.groupby('split').size())"],
     ["tables/M1_", "tables/efficiency", "tables/M2_", "tables/P2_series_"], ["print(pl.maps_recompute())"]),
    ("10_tables_figures", "Tables and figures; reproducibility check (R3)",
     "Which table feeds each figure (MANIFEST), the figures regenerated from results/seb (src/figs/, make fig_<name>), and R3: "
     "from-scratch re-runs of 1 member per glacier with all seeds vs the delivered CSVs.",
     ["print(pl.manifest())", "r = pl.r3()\ndisplay(r['R3_summary'])",
      "figs = pl.figures() if (pl.Path(pl.REPO) / 'src' / 'seb' / 'figs').exists() else []\nprint(figs if figs else 'no figure scripts yet (src/figs/)')"],
     [""], []),
]
NB.mkdir(parents=True, exist_ok=True)
for name, title, text, cells, prefixes, recompute in STAGES:
    nb = nbf.v4.new_notebook()
    nb.cells.append(nbf.v4.new_markdown_cell(f"# {name[:2]}. {title}\n\n{text}\n\nModes: `RECOMPUTE = False` (default) reads `results/seb/` and checks md5; "
                                             "`RECOMPUTE = True` re-executes this stage on the cluster (see `src/pipeline.py`)."))
    p = nbf.v4.new_code_cell("RECOMPUTE = False")
    p.metadata["tags"] = ["parameters"]
    nb.cells.append(p)
    nb.cells.append(nbf.v4.new_code_cell(SETUP))
    nb.cells.append(nbf.v4.new_markdown_cell("## Delivered results (md5)"))
    nb.cells.append(nbf.v4.new_code_cell(CHECK.format(prefixes=repr(prefixes))))
    nb.cells.append(nbf.v4.new_markdown_cell("## Tables"))
    for c in cells:
        nb.cells.append(nbf.v4.new_code_cell(c))
    if recompute:
        nb.cells.append(nbf.v4.new_markdown_cell("## Recompute (only with RECOMPUTE = True)"))
        nb.cells.append(nbf.v4.new_code_cell("if RECOMPUTE:\n" + "\n".join("    " + x for x in recompute)))
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nbf.write(nb, NB / f"{name}.ipynb")
    print(name)
