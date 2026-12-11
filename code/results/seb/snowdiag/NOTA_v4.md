# Nota snowdiag v4 (snowdiag_v2/, 10-dic): cadena efectiva de TropSEB, registro de masa con F5 y posproceso corregido

Solo lectura y posproceso. **No se corrió ningún modelo** ni se cambiaron ecuaciones. `snowdiag_v1/` (NOTA, NOTA_v2, NOTA_v3, CODE_FRAGMENTS, `events*.csv`, `mass_ledger_*.csv`) queda sin cambios como registro. Detalle en `TRAZA.md` y `CODE_FRAGMENTS_v2.md`.

## 1. Qué código produjo `tropseb/out/p2diag/snow_daily_point.csv`
- **Job 1583928** (7-dic, 18:36–19:15) corrió `tropseb/p2diag/snow_diag.py`.
- **Código de base:** `m2_env.sh` verificó el manifiesto m2_freeze de `diag/code_fcf185c_ro` (fcf185c, 34 archivos, sin ABORT) y fijó `PYTHONPATH` a esa copia. Por eso `glacierkd.m2`, `m2_train` y `cosipy_point` son los congelados.
- **Modelo:** se construyó con `baseline_v2_577/code/v2_model.make_model` (md5 d4c85c79…, idéntico a `v2_base/v2_model.py`). `make_model` reemplaza en memoria `M2Point._pre` y `_post` con F1–F8 y agrega el estado `v2_buf`.
- **El manifiesto m2_freeze no cubre `v2_model.py`, `snow_diag.py`, `hru_run.py` ni `remesh_schemes.py`.** La evidencia sobre esos archivos es otra:
  - sus fechas de modificación son anteriores al job;
  - `baseline_v2_577/MANIFEST.md5` (7-dic 00:30) los incluye y hoy verifica OK;
  - sobre todo, la réplica bit a bit de la sección 3.
- **El hash del `m2.py` original no identifica las funciones que corrieron:** las ejecutadas son la fuente parcheada, que no existe como archivo (`effective_source/`).

## 2. F5 (texto exacto en TRAZA.md §3)
- **Nieve:**
  - la nieve nominal `snow_in = rrr · fracción de nieve` entra a un buffer (estado `v2_buf`, kg m⁻²);
  - cuando el buffer llega a 0.001·ρ_f se libera **entero** como capa (`sf = buf/ρ_f`; con F6 la capa contiene exactamente esa masa) y el buffer vuelve a 0;
  - la edad de la nieve (`hours`) solo se reinicia al liberar.
- **Lluvia:** `rain = rrr − snow_in`, **sin umbral**.
- **Exportación:**
  - `snowfall` = masa liberada en la hora;
  - `rain` = lluvia nominal;
  - `snow_in` y `buf` existen en el diccionario de salida pero no estaban en `KEEP`, así que no se exportaron.

## 3. Registro de masa con F5 (`src/mass_ledger_v2.py`; `mass_ledger_v2_summary.csv`, `mass_ledger_v2_daily_<CODE>.csv`)
Réplica hora por hora de F5 sobre el mismo forzante (cargador `M2Data` congelado, solo datos), con los mismos parámetros, el mismo spin-up y la misma validez horaria:

| | ZON 487 | AG 495 | ANT 536 |
|---|---|---|---|
| máx. \|exportado − réplica F5\| diario, nieve / lluvia | 0.0 / 0.0 mm | 0.0 / 0.0 | 0.0 / 0.0 |
| máx. \|exportado − nominal\| diario, nieve | 0.18 mm | 0.17 | 0.19 |
| máx. \|exportado − núcleo anterior (umbral que borra)\| diario, nieve / lluvia | 1.71 / 1.33 mm | 1.61 / 1.61 | 1.93 / 1.65 |
| buffer máximo | 0.18 mm w.e. | 0.18 | 0.20 |
| cierre en la ventana continua: nominal − liberada − Δbuffer | 0.0 mm | 0.0 | 0.0 |

**Lectura:**
- La coincidencia de la exportación con los valores "pre-umbral" que NOTA_v3 dejó como "inconsistencia no resuelta" **se explica por F5**:
  - la lluvia exportada es la nominal porque no tiene umbral;
  - la nieve exportada es la nominal desplazada por el buffer pendiente (≤ 0.20 mm w.e.; diferencias diarias ≤ 0.19 mm).
- El registro de masa de snowdiag_v1 (`mass_ledger.py`) replicaba el núcleo anterior, que borra la nieve y la lluvia pequeñas sin buffer. **Ese núcleo no corrió** en este job, así que sus columnas "deleted_small_snow/rain" de TropSEB **no describen** esta corrida. Las de COSIPY siguen válidas.
- Con lo anterior no se atribuye nada a un fallo de masa. Además, el estado (capas, SWE) sigue sin exportarse: la masa por capa y su persistencia no se pueden comprobar con estas salidas.

## 4. Posproceso corregido (`src/snowdiag_v2.py`; reglas escritas en su encabezado antes de correr)
Corrige `snowdiag.py` / `snowdiag_v1b.py` en cinco puntos:
1. El **incremento** respecto al espesor previo (sd − sd_antes > 0.005 m) y la **presencia absoluta** (sd > 0.005 m) van en columnas separadas, cada una con su "pérdida".
2. **El análisis horario de COSIPY va aparte** (`events_v2_cosipy_hourly.csv`, `summary_v2_cosipy_hourly.csv`). La comparación común de todos los modelos usa solo valores diarios en el mismo soporte (`events_v2_daily_common.csv`, `summary_v2_daily_common.csv`).
3. El seguimiento **termina en lo primero que ocurra** de lo siguiente; las métricas del modelo se toman solo dentro de ese tramo:
   - el primer retorno observado;
   - un hueco de albedo observado;
   - nueva precipitación (cualquier día con P ≥ 1 mm después del episodio);
   - una fecha excluida;
   - 30 días.
4. Los **episodios se recortan** en la primera fecha excluida (split distinto al del día de inicio).
5. **Albedo previo, máximo absoluto y amplitud** van en columnas separadas, para lo observado y para cada modelo.

**Qué cambió frente a v1** (`compare_v1_v2.csv`, `compare_v1_v2_events.csv`):
- **Eventos:**
  - Se recortan 11 episodios: AG 1, ANT 4, ZON 6.
  - Un evento B de ANT (val, 2007-06-06) deja de serlo: la amplitud baja de 0.19 a 0.009 al recortarse en la fecha excluida.
  - Cambian el pico y la amplitud de 2 eventos de ANT.
  - Los B con previo limpio no cambian: AG 124/26, ANT 48/6, ZON 43/15 (train/val).
  - En 6 eventos de ZON el seguimiento termina en el último día válido antes del hueco, en vez del día del hueco.
- **Motivos de fin** en los B: retorno observado 286, nueva precipitación 118, hueco 6, fecha excluida 1.
- **El cambio principal es de soporte.** La "pérdida de nieve simulada con la superficie observada todavía clara" de v1b (y de la distinción 2 de NOTA_v3) mezclaba soportes: en COSIPY usaba ventanas horarias de mediodía y en TropSEB medias diarias. Separados, en train/val:

  | | COSIPY, diario común: incremento perdido | COSIPY, horario (ventanas de mediodía): incremento perdido | TropSEB, diario común: incremento perdido | TropSEB, diario común: presencia absoluta perdida |
  |---|---|---|---|---|
  | ZON | 0.23 / 0.13 (793); 0.28 / 0.33 (915) | 0.56 / 0.53 (793); 0.53 / 0.67 (915) | 0.30 / 0.33 | 0.26 / 0.27 |
  | AG | 0.17 / 0.15 | 0.68 / 0.46 | 0.24 / 0.46 | 0.19 / 0.46 |
  | ANT | 0.04 / 0.17 (795); 0.10 / 0.00 (959) | 0.40 / 0.33; 0.50 / 0.50 | 0.06 / 0.00 | 0.04 / 0.00 |

  Con el soporte diario común, **COSIPY pierde igual o menos que TropSEB en ZON y AG**. En ANT el resultado es mixto y hay pocos eventos en val (6). Las cifras altas de COSIPY (46–70 %) son del soporte horario y no se comparan con las diarias de TropSEB.
- **Sin nieve absoluta en ningún día claro del tramo** (diario común): COSIPY ZON 793 0.77 / 0.87; COSIPY ZON 915 0.42 / 0.60; TropSEB ZON 0.19 / 0.13; COSIPY AG 0.29 / 0.19; TropSEB AG 0.16 / 0.19; COSIPY ANT 795 0.40 / 0.67; TropSEB ANT 0.00 / 0.17.
- **Albedo, separado** (medianas de B limpios):
  - lo observado:
    - previo: 0.17–0.34;
    - máximo: 0.56–0.74;
    - amplitud: 0.24–0.48;
  - COSIPY:
    - previo: 0.35–0.50;
    - máximo: 0.46–0.83;
    - amplitud: 0.00–0.21;
  - TropSEB:
    - previo: 0.22–0.76 (ANT train 0.76: hay nieve simulada antes del episodio);
    - máximo: 0.32–0.91;
    - amplitud: 0.05–0.11.

  El aclaramiento simulado sigue siendo mucho menor que el observado. En TropSEB ANT, un albedo previo alto hace pequeña la amplitud aunque el máximo sea alto: por eso se separan.
- **Horario de COSIPY** (incremento, tramo cortado): H0 = sin incremento detectable, H1 = aparece y desaparece antes del mediodía observado siguiente, H2 = sigue presente en ese mediodía.

  | | H0 | H1 | H2 |
  |---|---|---|---|
  | ZON 793 | 0.40–0.44 | 0.49–0.60 | 0.00–0.07 |
  | ZON 915 | 0.23–0.27 | 0.47–0.73 | 0.00–0.30 |
  | AG | 0.08 | 0.38–0.68 | 0.23–0.54 |
  | ANT | 0.08–0.33 | 0.33–0.50 | 0.17–0.48 |

  Son prácticamente iguales a v1b.

## 5. Distinciones de NOTA_v3 (se conservan; se actualizan los puntos 2 y 3)
1. **"No visible en la media diaria" no equivale a ausencia de depósito.**
   - En COSIPY, a escala horaria, la mayoría de los episodios sí tiene incremento, que aparece y desaparece entre dos mediodías observados (H1 0.38–0.73 según glaciar, miembro y split). Quedan sin incremento detectable el 8–44 % (H0).
   - En TropSEB no hay salidas horarias, así que no se distingue. Además, con F5 la nieve bajo 0.001 m de profundidad queda en el buffer y no entra en `snowheight` hasta liberarse.
2. **Nieve simulada ausente con la superficie observada todavía clara es una discrepancia *compatible con* persistencia insuficiente; no identifica su causa.**
   - Las cifras dependen del soporte y se reportan por separado (tabla §4): en el diario común, 0.00–0.46; en COSIPY horario, 0.33–0.68.
   - Puede venir de fusión o compactación rápidas, de un depósito chico, de la partición de fase o del forzante.
3. **(Actualizada) La nevada exportada por TropSEB es la masa liberada del buffer F5, no la nevada nominal ni la umbralizada del núcleo anterior.**
   - Por el código efectivo, esa masa entra como capa completa (F6).
   - La réplica F5 coincide con la exportación con diferencia 0.0. La "inconsistencia entre el código leído y la salida" de NOTA_v3 venía de haber leído el núcleo anterior, que no corrió.
   - Sigue sin exportarse el estado (capas, SWE): la masa en el manto y su persistencia no se verifican con estas salidas.
4. **No puede evaluarse directamente la cantidad de nieve con las observaciones actuales.**
   - No hay SWE ni capas en ningún modelo.
   - No hay SR50 en ZON ni ANT.
   - En AG hay dh solo en val, con un único evento cubierto y dentro del ruido.
   - Un salto de albedo no mide SWE.

## 6. Lo que NO cambia
- COSIPY (el umbral sin buffer, verificado hora por hora en v1).
- El alcance del test ciego.
- Las versiones de COSIPY.
- Las interpretaciones compatibles y las explicaciones aún indistinguibles de NOTA_v3, salvo "masa incorporada frente a nominal" en TropSEB, que pasa a explicarse por F5.
- Las "siguientes opciones" de NOTA_v3 siguen **sin ejecutar**. Esta nota no autoriza ninguna corrida.
