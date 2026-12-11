# MANIFEST: pedido DASC / M1–M6 (10-dic-2026)

Test se abrió a las **16:56:51** (hora local). Después de esa hora no cambié ninguna decisión ni reajusté nada. Las figuras las hace Gianella: aquí solo va qué tabla alimenta cada figura propuesta. Los scripts están en `model_v8/src/` (rama seb) y los jobs en `model_v8/slurm/jobs_m2.txt`. Los md5 de todos los archivos están en `MD5SUMS.txt`, en la raíz del zip.

| figura propuesta | tabla(s) | columnas clave | script | jobs |
|---|---|---|---|---|
| **F1. Mapas de SMB por HRU**: control, +2 K y ΔSMB; teacher frente a DD, Oerlemans y LUPI L2; 7 glaciares | `dasc/M1_hru_smb_<CODE>.csv` + `dasc/M1_cells_<CODE>.csv` (celda→hru_id; unir por hru_id) + `dasc/M1_outline_mask_<CODE>.csv` (o `M1_outline_rgi7/<CODE>_rgi7.gpkg`) | model, hru_id, smb_control, smb_T2, dsmb_T2, area_km2 / lon, lat, z, hru_id / lon1, lat1, lon2, lat2 | `dasc_maps.py` | login (sin job) |
| F1b. Perfil de SMB por banda de altura (alternativa a F1) | `dasc/M1_hru_smb_<CODE>.csv` (agrupar por band_m, ponderando por area_km2) | band_m, aspect_class, smb_* | `dasc_maps.py` | — |
| F1c. Comprobación de cierre de los mapas | `dasc/M1_check_<CODE>.csv` | dSMB_T2_from_hru frente a dSMB_reference | `dasc_maps.py` | — |
| **F2. Eficiencia**: parámetros, MACs, costo por glaciar-año | `dasc/efficiency.csv`, `dasc/M2_efficiency_calib_memory.csv`, `dasc/efficiency_today.csv` (núcleo·h y GPU·h de hoy), `dasc/efficiency_today_jobs.csv` | n_params, MACs_per_input_day, train_s_per_run_median, inference_s_per_glacier_year, cost_per_glacier_year, alloc_core_s_per_run, maxrss_per_process_GB | `dasc_efficiency.py`, `dasc_efficiency_m2.py` | sacct |
| **F3. Curvas de aprendizaje**: ML1, ML2, ForcingNet | `dasc/P1_curves_long.csv` (ML1 y ML2: 7 miembros × 5 semillas; ForcingNet: semillas 20261210–14) + `forcingnet_hist_s15/<CODE>_hist.csv` (ForcingNet: semillas 20261215–19) | model, code, member, seed, epoch, loss_train, loss_stop, loss_val, best_epoch | `ml_student_v3.py` (ML_HIST=1), `forcingnet_v8b.py`, `dasc_summary.py` | 1585508–11, 1585512, 1585517 |
| F3b. Todas las curvas de ML (84 miembros × 10 semillas) | `ml_stop15n/hist/*_hist.csv` | ídem | `ml_student_v3.py` | 1585508–11 |
| **F4. Razón ΔSMB(+2) student/teacher por glaciar** (60 frente a 300 épocas, parada vieja frente a corregida) | `dasc/P0_P0b_by_glacier.csv`, `dasc/P0_P0b_summary.csv` | version, model, code, frac_hit_cap, ratio_median, n_train_days, n_stop_days / glacier_equal, members_pooled_median | `dasc_summary.py` | 1585506–11 |
| **F5. Series diarias** (balance, albedo y cobertura; control y +2; etiqueta train/val/test) | `dasc/P2_series_<CODE>.csv` | split; teacher_mb_*, teacher_albedo_noon, teacher_cover; oerlemans_*; lupi_L2_*; ML1_mb_*_{p10,median,p90}; ML2_mb_* | `dasc_test_structured.py`, `dasc_summary.py` | 1585513, 1585508–11 |
| **F6. Métricas en test** frente al teacher (por student, igual peso por glaciar y agrupando miembros) | `dasc/P3_test_summary.csv` (y `dasc/P3_test_members.csv` por miembro) | family, metric, glacier_equal_mean, members_pooled_mean, mean_sd_over_seeds_or_starts | `dasc_test_structured.py`, `dasc_summary.py` | 1585513 |
| **F7. Teacher y students frente al balance observado en test** | `dasc/P3_test_obs.csv` (+ `dasc/test_obs_teacher_<CODE>.csv`) | family, code, member, n_obs_years, RMSE_obs_mean, RMSE_obs_sd, bias_obs_mean | ídem | 1585513 |
| **F8. Línea base sin destilación** (RMSE de val y test frente a lo observado; ΔSMB(+2) frente al rango COSIPY) | `dasc/P4_baseline_obs.csv` | code, model, is_best_of_10, train_RMSE, RMSE_val_obs, RMSE_test_obs, dSMB_T2, cosipy_dSMB_median/min/max, edge | `dasc_baseline_obs.py` | 1585514 |
| F9. Búsqueda de hiperparámetros P6 (24 pruebas, 1 semilla) + re-evaluación R0b (top 3 + por defecto, 10 semillas, solo val) | `dasc_hpo_r0b/P6_table_24_plus_4.csv`, `dasc_hpo_r0b/R0b_reeval.csv`, `dasc_hpo_r0b/R0b_per_seed.csv`, `dasc_hpo_r0b/R0b_decision.yaml`, `dasc_hpo/hpo_trials.csv` | net, stage, config, hidden, layers, lr, dropout, weight_decay, seq, n_seeds, score, score_sd | `dasc_hpo_select.py`, `dasc_hpo_r0b.py` (reglas: `configs/dasc_hpo.yaml`, `dasc_hpo_r0b2.yaml`) | 1585516, 1585521–22 |
| F10. Configuración final (= por defecto) frente a las candidatas: val de todas, test solo de la final; orden de las horas | `dasc_hpo_r0b/R0_final_vs_candidates.csv`, `dasc_hpo_r0b/R0_timeline.csv`, `dasc_hpo/P6_provenance_checks.csv`, `P6_provenance_dates.csv`, `P6_reference_full_vs_nofull.csv` | role, metric, glacier_equal, members_pooled / step, time, evidence | `dasc_hpo_compare.py`, `dasc_hpo_provenance.py` | — |

## Tablas corregidas de la tarde (incluidas sin cambios; `corrected_csv/`)
- `students_scorecard_v2_harmonized.csv`, con los dos resúmenes (igual peso por glaciar y agrupando miembros); `paired_differences_v2_harmonized.csv`; `threshold_sensitivity_v2_harmonized.csv`; `multistart_dSMB_distribution_v2_harmonized.csv`; `teacher_dSMB_harmonized.csv`.
- L2 frente a L2_annual: `lupi_vs_annual/*.csv`.
- Auditoría de α_ice / T50 y del resto de parámetros fijos: `audit_fixed_params.csv`.

## Declaraciones
- Los students ML (ML1, ML2, ML multi) son de glaciar completo: no tienen mapa por HRU.
- **TropSEB por HRU:** no está en las salidas guardadas (solo el total glaciar). La re-simulación está preparada y no lanzada (ver REPORTE_SEB.md, M1).
- **Ganadora de 1 semilla de P6:** sus corridas se cancelaron (R0b); las salidas que alcanzaron a escribirse con test (`dasc_hpo/winner_summary.csv`, `winner_ML2_members.csv`, `winner_ML*/`) no se leyeron y **no van en el paquete**.
- **ML multi en test:** no disponible. Los modelos no se guardaron y no se reentrenan después de abrir test.
- **ML1 y ML2 frente a lo observado:** solo para los miembros seleccionados con predicciones guardadas que tienen años observados en test (AG, ANT, YAN, ZON).
- **ML sin destilación:** no existe un balance diario observado glaciar-wide con el cual entrenarlos.
