# SEB_PROJECT: code, result tables and data

This repository holds the code and the result tables of SEB_PROJECT. The large data are distributed as a GitHub Release.

## code/
Everything needed to rerun the students and the networks, and to rebuild the tables of the project. See `code/README.md` for the environment, the order of execution and the seeds.
- `src/`: the scripts.
  - **students:** simplified energy balance, multistart, LUPI L2 and L2_annual;
  - **networks:** `ml_student_v3` and related, the multi-glacier LSTM, ForcingNet v8c, the P6 search and the R0b re-evaluation;
  - **analysis:** metrics, bootstrap and final tables;
  - **common:** paths, seeds, pipeline.
- `configs/`: settings and seeds (`seeds.yaml`: 20261210–20261219).
- `notebooks/seb/`: the 10 stage notebooks, stored without outputs.
- `weights/`: saved weights of ML1 / ML2 (final configuration), the multi-glacier LSTM and ForcingNet. Retraining with the same seeds reproduces them exactly.
- `results/`: the result tables of the project and of the retrainings, with `MD5SUMS.txt`.
- `environment.yml`, `conda-lock-linux-64.txt`, `requirements-lock.txt`: exact environment.

## Data (GitHub Release `v1.0`, `data_release_SEB_PROJECT.zip`)
Download it from the Releases page and unpack it. `README_data.md` inside describes every file, its variables, units and origin:
- **Forcing:** reconstructed hourly forcing of the 7 glaciers, with the origin of every hour.
- **Splits:** `splits_v8.csv` and the model windows.
- **COSIPY:** the 84 GLUE members, their parameters, the HRU definition and their daily outputs in control and +2 °C (SMB, albedo, snow cover).
- **Degree-day and PDD:** calibrated with observations (parameters and daily outputs).
- **TropSEB:** members, parameters, variants and the outputs used in the project (benchmark500, scorecard, snowdiag_v2, eval).
- **Observations:** observed annual mass balance and daily station albedo.

The paths of the original workspace are written as `${gia_root}` and `${cosipy_v8}`. Set them as environment variables; `code/configs/paths.yaml` reads them.

The COSIPY code, the forcing reconstruction code, and the degree-day / PDD and TropSEB code are not part of this repository.
