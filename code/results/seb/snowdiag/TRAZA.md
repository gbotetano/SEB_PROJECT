# TRAZA de la cadena efectiva que escribió `tropseb/out/p2diag/snow_daily_point.csv` (snowdiag_v2, 10-dic; solo lectura)

Las rutas son relativas a `<m2> = ${gia_root}/model_v8_dev/m2`. Los md5 de las copias exactas están en `code_export/MD5SUMS.txt`.

## 0. El job
- **Job 1583928** `tropseb_snowdiag`, del 2026-12-07 18:36:49 a 19:15:40, COMPLETED (sacct).
  - Orden: `sbatch -J tropseb_snowdiag -c 2 --mem=16G -t 01:30:00 job.sbatch p2diag/snow_diag.py`.
  - Log: `tropseb/logs/tropseb_snowdiag_1583928.out` (copia en `code_export/`).
- `tropseb/job.sbatch` exporta `CODE=<m2>/diag/code_fcf185c_ro` y hace `source model_v8/slurm/m2_env.sh`. Ese script:
  1. escribe la línea `code fcf185c from .../code_fcf185c_ro on crest-c028 at 2026-12-07 18:36:49` (la primera del log);
  2. verifica `MANIFEST.md5` de la copia congelada y aborta ante cualquier cambio. El log no tiene ABORT;
  3. fija `PYTHONPATH=$CODE/src`.
- **Manifiesto m2_freeze verificado por el job:** `diag/code_fcf185c_ro/MANIFEST.md5` (md5 22da28eb0eebfc499fd897d23edd1a56; 34 archivos de `src/`; HASH = fcf185c).
  - Hoy también verifica OK (`md5sum -c`).
  - **Ese manifiesto cubre solo `src/` congelado** (`glacierkd/*`). **No cubre** `baseline_v2_577/code/v2_model.py`, `tropseb/p2diag/snow_diag.py`, `tropseb/hru_run.py` ni `baseline_v2_577/v2_remesh/remesh_schemes.py`. El log solo registra el hash del congelado.
- **Evidencia para los archivos fuera del manifiesto:**
  - **(a) Fechas.** Todos tienen fecha de modificación anterior al inicio del job, y ninguno cambió después:

    | archivo | fecha de modificación |
    |---|---|
    | snow_diag.py | 18:36:41 (8 s antes del inicio) |
    | v2_model.py | 6-dic 20:14 |
    | hru_run.py | 7-dic 07:41 |
    | remesh_schemes.py | 5-dic 21:23 |
    | config_577.json | 6-dic 23:54 |

  - **(b) Manifiesto de la línea base.** `baseline_v2_577/MANIFEST.md5` (7-dic 00:30, anterior al job) incluye `code/v2_model.py` d4c85c79a1691f4177e523b874a0d173, `v2_remesh/remesh_schemes.py` y `config_577.json`, y hoy verifica OK. `v2_base/v2_model.py` es byte-idéntico (d4c85c79…).
  - **(c) Réplica bit a bit.** La réplica hora por hora de F5 reproduce la exportación con diferencia **0.0** (sección 6). Es la evidencia directa de que en memoria corrió el `_pre` parcheado y no el núcleo de fcf185c.
- **El hash de `m2.py` (21c7b7bc…) no identifica las funciones que corrieron.** `v2_model` toma la fuente de `M2Point._pre` / `_post` de ese archivo, le aplica reemplazos textuales y la ejecuta (`exec`) en una copia del espacio de nombres de m2. Las funciones que corren no existen como archivo; solo se reconstruyen aplicando los reemplazos (sección 3).

## 1. Imports (snow_diag.py l. 21–35; resolución reproducida hoy con el mismo sys.path, solo imports)
`sys.path[:4]` = `[<m2>/tropseb, <m2>/baseline_v2_577/code, <m2>/tropseb/p2diag (script), <m2>/diag/code_fcf185c_ro/src (PYTHONPATH)]`.

| import | archivo resuelto | md5 |
|---|---|---|
| `v2_model as V` | `<m2>/baseline_v2_577/code/v2_model.py` | d4c85c79a1691f4177e523b874a0d173 |
| `glacierkd.m2 as M` (también `V.M`; `V.M is M` → True) | `<m2>/diag/code_fcf185c_ro/src/glacierkd/m2.py` | 21c7b7bcb11e490be5525c33dab50685 |
| `glacierkd.m2_train as T` | `.../code_fcf185c_ro/src/glacierkd/m2_train.py` | 6710dd8b5846f1abbd2ac361c0a89fc0 |
| `glacierkd.cosipy_point as cp` | `.../code_fcf185c_ro/src/glacierkd/cosipy_point.py` | 71e7325363a4fd8507caad18106af0ec |
| `hru_run.design, P_KEYS` | `<m2>/tropseb/hru_run.py` | 49a23e032cbc9363189c6f29b2a7fc27 |
| `remesh_schemes` (lo importa v2_model) | `<m2>/baseline_v2_577/v2_remesh/remesh_schemes.py` | 572c978f412205d4cbc9fb1670bbd058 |

El paquete `glacierkd` instalado en modo editable en el entorno `teacher` (`${home}/glacier_kd`) **no** se usa: PYTHONPATH va antes que site-packages.

## 2. Constructor
- `snow_diag.py` l. 50–57 arma `cfg`, `p` con `V.default_cfg` / `V.default_params`. Luego aplica `config_577.json` y los 11 valores LHS del principal de `out/sel500` (ZON 487, AG 495, ANT 536). Por último, `model = V.make_model(cfg, first_h=0.01)`.
- `V.make_model` (v2_model.py l. 259):
  - `pre = _patched(M.M2Point._pre, REPL_PRE, {})` y `post = _patched(M.M2Point._post, REPL_POST, {"_alb_v3": _alb_v3})`;
  - la clase `V3(M.M2Point)`, con `_pre = pre`, `_post = post` y su propio `step`.
  - `CosipyPoint.__init__` (cosipy_point.py l. 795) enlaza `self._pre_fn, self._post_fn = self._pre, self._post`, es decir, las versiones parcheadas. No hay `torch.compile` en snow_diag.
- `V.M2State` se reemplaza por `V3State` en el módulo m2 (v2_model.py l. 126: `M.M2State = V3State`). Así, `run_days` e `initial_state` construyen estados con `v2_buf`, que vale 0 al inicio.

## 3. Parches (v2_model.py l. 129–207, aplicados en `_patched` l. 210: cada `old` debe aparecer exactamente 1 vez, con assert; luego `exec`)
- **REPL_PRE** (3 reemplazos):
  - **F5** (partición exacta y buffer);
  - **F6** (`add_ti = rho_f / RHO_ICE`);
  - el `return` que agrega `buf_new, snow_in`.
- **REPL_POST** (9 reemplazos):
  - la desempaquetadura de `scal`;
  - el albedo v3;
  - **F7 y F8** (la capa que se funde entera por la radiación penetrante, o que queda con menos de 1e-9 m, pasa a percolación);
  - **F1, F2, F4** (evaporación, agua de capas removidas, deposición) y el mosaico;
  - **F4** en la capa superior;
  - `S_E`;
  - el `water` con `pen_lost − evap_w`;
  - **F3** (densificación con h·ρ constante);
  - el dict de salida con `buf`, `snow_in`, `ext`, etc.
- **F8 existe:** es parte del reemplazo `gone_p` (REPL_POST, v2_model.py l. 148; docstring l. 22).
- Fuente efectiva reconstruida, sin ejecutar ningún step:
  - `effective_source/M2Point_pre_effective_v2_model.py` (frente a `..._frozen_fcf185c.py`);
  - `effective_source/M2Point_post_effective_v2_model.py`;
  - `effective_source/V3_step_effective.py`.

### F5 completo (texto exacto de REPL_PRE[0], v2_model.py l. 130–139)
Reemplaza:
```
        sf = (rrr / 1000.0) * (RHO_W / rho_f) * snow_frac
        rain = rrr - sf * (rho_f / RHO_W) * 1000.0
        sf = torch.where(sf < MIN_SNOWFALL, torch.zeros_like(sf), sf)
        rain = torch.where(rain < MIN_SNOWFALL * rho_f, torch.zeros_like(rain), rain)
```
por:
```
        snow_in = rrr * snow_frac
        rain = rrr - snow_in
        buf = s.v2_buf + snow_in
        rel = buf >= MIN_SNOWFALL * rho_f
        sf = torch.where(rel, buf, torch.zeros_like(buf)) / rho_f
        buf_new = torch.where(rel, torch.zeros_like(buf), buf)
```
Unidades: `rrr` en mm = kg m⁻²; `MIN_SNOWFALL` = 0.001 m (cosipy_point.py l. 33), así que el umbral del buffer es 0.001·ρ_f kg m⁻²; `sf` en m de nieve fresca.

Consecuencias en el `_pre` efectivo:
- `snowing = sf > 0` (y con ello `hours`, la edad de la nieve) solo se reinicia cuando **se libera el buffer**;
- `add_h = sf`: la capa nueva contiene la masa completa del buffer (con F6, ti = ρ_f/ρ_ice);
- la lluvia **no tiene umbral**.

## 4. Step (`V3.step`, v2_model.py l. 268–303)
1. `stack, scal, closed = self._pre_fn(st, f, p)` (el `_pre` parcheado).
2. `col = RS.remap(*stack, mass=True, r=1, first_h=0.01)` (malla en masa; `remesh_closed` anulado en `_patched`).
3. `new, out = self._post_fn(...)` (el `_post` parcheado).
4. El estado nuevo agrega `out["buf"]` como `v2_buf` (l. 295).
5. Las columnas agotadas (`v2_dead`) ponen NaN en las salidas excepto `ext`, `runoff`, `buf`, `snow_in`. En el punto (columna de 500 m de hielo) no ocurre.

## 5. Salidas → run_days / KEEP → CSV
- **Diccionario de salida del `_post` efectivo** (`effective_source/M2Point_post_effective_v2_model.py` l. 235–236):
  - `snowfall = sf * (rho_f / RHO_W) * 1000.0`, es decir, la **masa liberada del buffer** en mm w.e. (0 en las horas en que solo acumula);
  - `rain = rain`, es decir, **rrr − snow_in, sin umbral**;
  - además existen `snow_in` (nominal) y `buf` (estado), pero **no están en KEEP** y no se exportaron.
- **`m2_train.run_days`** (l. 250–270):
  - por hora: `model.step`, y luego `merge_valid` (en las horas no válidas se conserva el estado anterior, incluido `v2_buf`);
  - con `keep=True`: `torch.stack([o[k] for k in KEEP])` y suma diaria ponderada por la validez de la hora.
  - `KEEP` (l. 273) = smb, melt, sublim, **snowfall, rain**, sw_net, lw_net, H, LE, B, QR, Qmelt, albedo, Ts, **snowheight, snow_frac**.
- **snow_diag.py** (l. 63–72, 82–86):
  - spin-up: días 0..364 desde el estado inicial (buffer 0); luego los días 0..ND−1 con el estado arrastrado;
  - columnas del CSV:

    | columna del CSV | origen |
    |---|---|
    | `snowfall_mm` | `ext[:, K["snowfall"]]`: suma diaria de las liberaciones del buffer (post-buffer) |
    | `rain_mm` | `ext[:, K["rain"]]`: lluvia sin umbral (igual a la nominal) |
    | `P_forcing_mm` | `D.F[:, g, 5]` sumado: RRR del forzante **antes** de rrr_mult |
    | `snowheight_m` | suma diaria de `snowheight` / 24 = espesor medio de las capas con ρ < 900; el buffer no liberado no está en capas y es siempre < 0.001 m de profundidad por construcción |
    | `snow_frac` | /24 |
    | `melt` | suma diaria |
    | `alb_mod` | albedo de mediodía (`daily`) |

## 6. Comprobación (posproceso, sin simular): `src/mass_ledger_v2.py` → `mass_ledger_v2_summary.csv`, `mass_ledger_v2_daily_<CODE>.csv`
- **Método:**
  - el mismo forzante, leído con `M.M2Data(device='cpu').to_windows()` del código congelado (solo datos);
  - los mismos parámetros (`config_577.json` + los LHS del principal, verificados contra `v2recal_members.csv`);
  - el mismo orden (spin-up de 365 días con buffer 0 y luego la corrida) y la misma validez horaria;
  - réplica aritmética de F5.

| | ZON 487 | AG 495 | ANT 536 |
|---|---|---|---|
| máx. \|exportado − réplica F5\| diario, nieve / lluvia (mm) | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 |
| máx. \|exportado − nominal\| diario, nieve (mm) | 0.176 | 0.170 | 0.193 |
| máx. \|exportado − admitido por el núcleo anterior\| diario, nieve / lluvia (mm) | 1.71 / 1.33 | 1.61 / 1.61 | 1.93 / 1.65 |
| días train+val | 4816 | 2636 | 994 |
| nieve nominal / liberada / exportada en train+val (mm) | 8832.50 / 8832.80 / 8832.80 | 3568.93 / 3568.82 / 3568.82 | 3588.18 / 3588.18 / 3588.18 |
| lluvia F5 = exportada (mm) | 1467.24 | 8402.09 | 760.38 |
| buffer máximo (mm w.e.) | 0.176 | 0.176 | 0.203 |
| cierre en la ventana continua (6772 días): nominal − liberada − Δbuffer (mm) | 0.0 | 0.0 | 0.0 |
| días en que liberada ≠ nominal (> 0.01 mm) | 1040 | 1573 | 162 |

- **Por qué difieren las sumas de train+val (≈ 0.3 mm):** esos días no son contiguos, y el buffer también se mueve en los días "other".
