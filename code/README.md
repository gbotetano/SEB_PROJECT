# SEB_PROJECT: code release (students, networks, analysis)

Code + small tables. The large data (forcing, COSIPY member outputs, TropSEB outputs, observations) are in `data_release_SEB_PROJECT.zip` (GitHub Release;
variables, units and origin in its `README_data.md`).

**Not included:** the COSIPY code (release 2.0.3, cited), the forcing reconstruction code, the degree-day / PDD calibration code and the TropSEB code.
Their outputs are in the data release.

Two scripts here contain the DD / PDD prediction formula: `src/analysis/dasc_test_structured.py` and `dasc_maps.py`. They apply already-calibrated parameters, in two lines, for the test metrics and the HRU maps.

## Setup
```bash
conda create -n seb --file conda-lock-linux-64.txt          # exact conda build (environment.yml: same versions)
conda activate seb; pip install --no-deps -r requirements-lock.txt   # pip-only packages (torch 2.15.0+cu132)
export gia_root=/path/to/workspace cosipy_v8=/path/to/cosipy_hpc_v8      # read by configs/paths.yaml
export PYTHONPATH=$PWD/src/common:$PWD/src/students:$PWD/src/networks:$PWD/src/analysis
```
- **Workspace (`gia_root`):** the unpacked data release, arranged as `${gia_root}/model_v8_dev/m2/seb` for the outputs.
- **Seeds:** `configs/seeds.yaml` (20261210–20261219 for starts, networks and bootstrap; P6 and R0b in `configs/dasc_hpo*.yaml`).
- **Determinism:** `configs/determinism.yaml`.
- **Hardware:** CPU AMD EPYC 9334 (1 core per run) and GPU NVIDIA H100 (ML multi-glacier, ForcingNet, P6); SLURM runners in `slurm/`.

## Order of execution
1. **Teacher targets:** `src/analysis/teacher_dSMB_harmonized.py`, the harmonized ΔSMB(+2 K) of the 84 COSIPY members (daily member outputs in the data release).
2. **Structured students** (`src/students/`):
   - simplified energy balance: `student_oerlemans.py configs/student_oerlemans.yaml` (start 1), then `configs/multistart/student_oerlemans_s<seed>.yaml` (starts 2–10; LHS 2000 / 4000);
   - LUPI L1 / L2 / L2_annual: `lupi.py configs/lupi.yaml` (+ `configs/multistart/lupi_s<seed>.yaml`);
   - best of 10: `multistart_compare.py`;
   - L2 vs L2_annual: `lupi_vs_annual.py`;
   - criteria: `student_criteria.py`, `lupi_criteria.py`.
3. **Networks** (`src/networks/`):
   - ML1 / ML2, final protocol P0b: `ml_student_v3.py <CODE> <MEMBER> ML1|ML2 main 300` with `ML_STOP=train15n ML_FULL=1 ML_HIST=1 ML_SEEDS=<seeds.yaml ml_reported>` (add `ML_SAVEWEIGHTS=1` for weights), then `ml_summary.py`;
   - search P6: `slurm/gpu_hpo.sbatch` → `dasc_hpo_select.py select`;
   - R0b: `configs/dasc_hpo_r0b2.yaml` → `dasc_hpo_r0b.py` → `dasc_hpo_compare.py`, `dasc_hpo_provenance.py`;
   - ML1 multi-glacier, leave one glacier out: `ml_multi_test.py <seeds> 200` (GPU) → `ml_multi_test_summary.py`;
   - ForcingNet: `forcingnet_v8c.py <CODE> <seeds>` (GPU) → `forcingnet_v8c_summary.py`, `forcingnet_summary.py`.
4. **Analysis** (`src/analysis/`):
   - bootstrap and scorecard: `rigor_stats.py`, `students_scorecard.py` (`HARMONIZED=1`), `spearman_members.py`;
   - test metrics: `dasc_test_structured.py <CODE>`, `dasc_summary.py`;
   - maps: `dasc_maps.py <CODE>`;
   - costs: `dasc_efficiency*.py`, `costs_per_glacier_year.py`;
   - reproducibility: `r3_prepare.py`, `r3_compare.py`.
5. **Tables and notebooks:**
   - `src/common/export_results.py` writes `results/seb/` (`MD5SUMS.txt`);
   - the 10 notebooks `notebooks/seb/01_data_splits` … `10_tables_figures` call `src/common/pipeline.py`. They are stored without outputs; run them with `jupyter nbconvert --to notebook --execute --inplace` or `slurm/run_stage_notebooks.sbatch`. In check mode they read `results/seb/` and verify the md5.

## Saved weights (`weights/`)
Each `.pt` holds the `state_dict` and the input / target normalisation.

| folder | contents | runs |
|---|---|---|
| `ml_p0b/` | ML1 and ML2, final configuration (P0b): 84 members × 10 seeds × 2 networks | 1 680 |
| `ml_multi/` | ML1 multi-glacier: 7 folds × 10 seeds | 70 |
| `forcingnet_v8c/` | ForcingNet: 6 glaciers × 10 seeds | 60 |

Retraining with the same seeds reproduces the delivered results exactly. The checks (max |difference| = 0) are in `results/retrain/*/check_*.csv`.

The weights of the P6 / R0b search trials were not saved: they are selection runs, and only their val metrics are reported.

## Results
- `results/seb/`: every table of the report (`tables/`), per seed and per start (`per_seed/`), P6 / R0b (`hpo/`), R3 (`r3/`) and snowdiag, with `FILES.csv` and `MD5SUMS.txt`.
- `results/retrain/`: metrics of the retrainings with saved weights.
- `MANIFEST.csv` and `MD5SUMS.txt`: every file of `code/`.
