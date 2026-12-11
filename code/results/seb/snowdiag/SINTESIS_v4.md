# Síntesis snowdiag v4 (10-dic-2026, para la entrega DASC)

Documento nuevo. No modifica NOTA_v4.md, NOTA_v3.md ni ningún otro archivo de `snowdiag_v1/` o `snowdiag_v2/`. Es solo posproceso de salidas existentes: no se hizo ninguna corrida nueva para el diagnóstico de nieve. Cada número sale del archivo indicado.

## 1. Lo que se retira para esta corrida de TropSEB (job 1583928, `tropseb/out/p2diag/snow_daily_point.csv`; miembros ZON 487, AG 495, ANT 536)
- **Se retira el supuesto descarte de precipitación pequeña en TropSEB.** Las columnas "deleted small snow / rain" de TropSEB en `snowdiag_v1/mass_ledger_*.csv` y su lectura en NOTA_v3 replicaban el núcleo anterior (umbral que borra, `code_fcf185c_ro/src/glacierkd/m2.py` l. 335–346). Ese núcleo **no corrió**: el modelo se construyó con `v2_model.make_model`, que reemplaza `_pre`/`_post` con F1–F8 (TRAZA.md, `effective_source/`). Con F5:
  - la nieve bajo el umbral espera en un buffer y se libera entera;
  - la lluvia no tiene umbral.
- **Se retira la "inconsistencia entre el código y la exportación" atribuida al núcleo anterior.** La exportación coincide exactamente con la réplica de F5: máx. |exportado − réplica| diario = 0.0 mm en nieve y en lluvia en los tres glaciares (`mass_ledger_v2_summary.csv`). Las diferencias frente al núcleo anterior llegaban a 1.6–1.9 mm/día en nieve y a 1.3–1.6 mm/día en lluvia.
- Para COSIPY no se retira nada: su umbral sin buffer está verificado hora por hora (snowdiag_v1).

## 2. Dos cierres distintos
| cierre | qué compara | estado | fuente |
|---|---|---|---|
| **Entrada / buffer** (lo que entra a la superficie) | nevada nominal (RRR·rrr_mult·fracción de nieve) = masa liberada + Δbuffer; lluvia exportada = lluvia nominal | **Verificado**: residuo 0.0 mm en la ventana continua; buffer máx. 0.18 / 0.18 / 0.20 mm w.e. (ZON / AG / ANT) | `mass_ledger_v2_summary.csv` |
| **Columna completa** (lo que pasa dentro del manto) | ΔM de la columna = entrada − escorrentía ± flujos de vapor, por capa (nieve, firn, hielo, agua) | **No verificado con estas salidas**: el job no exportó capas, SWE ni escorrentía de la columna, así que la masa en el manto y su persistencia no se pueden comprobar | — (REPORTE_M2 §21.1 define el criterio para v2: residuo horario relativo ≤ 1e-10; aquí no se comprobó para este job) |

Que la entrada cierre **no** demuestra que la columna cierre. Y que la columna no se pueda verificar **no** indica un fallo de masa: no se atribuye ninguno.

## 3. Resultados diarios y horarios, por separado (`summary_v2_daily_common.csv`, `summary_v2_cosipy_hourly.csv`)
- **Diario común** (todos los modelos en el mismo soporte de medias diarias): fracción de eventos en que el incremento simulado desaparece mientras la superficie observada sigue clara (train / val):
  - ZON: COSIPY 0.23 / 0.13 (793) y 0.28 / 0.33 (915); TropSEB 0.30 / 0.33.
  - AG: COSIPY 0.17 / 0.15; TropSEB 0.24 / 0.46.
  - ANT: COSIPY 0.04 / 0.17 (795) y 0.10 / 0.00 (959); TropSEB 0.06 / 0.00 (val con 6 eventos).
- **Horario, solo COSIPY** (ventanas de mediodía): la misma fracción es 0.33–0.68. Las clases H0 / H1 / H2 están en NOTA_v4 §4.
- Las cifras horarias **no se comparan** con las diarias de TropSEB, que no tiene salida horaria.

## 4. Albedo: previo, máximo y amplitud por separado (medianas de los eventos B con previo limpio, soporte diario; `summary_v2_daily_common.csv`)
| glaciar | split | obs. previo / máx / amplitud | COSIPY previo / máx / amplitud | TropSEB previo / máx / amplitud |
|---|---|---|---|---|
| ZON | train | 0.17 / 0.74 / 0.48 | 0.47 / 0.48 / 0.02 (793); 0.50 / 0.55 / 0.02 (915) | 0.27 / 0.33 / 0.06 |
| ZON | val | 0.26 / 0.72 / 0.43 | 0.47 / 0.47 / 0.00; 0.50 / 0.50 / 0.01 | 0.26 / 0.32 / 0.05 |
| AG | train | 0.19 / 0.62 / 0.38 | 0.35 / 0.46 / 0.06 | 0.32 / 0.42 / 0.06 |
| AG | val | 0.24 / 0.70 / 0.46 | 0.35 / 0.66 / 0.06 | 0.32 / 0.42 / 0.11 |
| ANT | train | 0.34 / 0.72 / 0.38 | 0.36 / 0.83 / 0.12 (795); 0.37 / 0.58 / 0.12 (959) | 0.76 / 0.91 / 0.10 |
| ANT | val | 0.33 / 0.56 / 0.24 | 0.36 / 0.57 / 0.21; 0.37 / 0.50 / 0.13 | 0.22 / 0.32 / 0.10 |

La amplitud simulada es menor que la observada en todos los casos. **Esa diferencia no se atribuye toda a nieve demasiado oscura**, porque los tres componentes se comportan distinto:
- **Previo demasiado claro:**
  - COSIPY en ZON (0.47–0.50 frente a 0.17–0.26) y en AG (0.35 frente a 0.19–0.24);
  - TropSEB en ANT train (0.76: había nieve simulada antes del episodio).

  Una superficie previa clara limita la amplitud aunque el máximo sea correcto. Su origen puede ser el albedo del hielo o del firn, o nieve residual; no se distingue aquí.
- **Máximo comparable o mayor que el observado:**
  - COSIPY ANT: 0.83 frente a 0.72 en train y 0.57 frente a 0.56 en val;
  - COSIPY AG val: 0.66 frente a 0.70.

  Ahí la nieve simulada no es más oscura que la observada en el soporte diario.
- **Máximo menor que el observado:** COSIPY ZON (0.47–0.55 frente a 0.72–0.74) y TropSEB en ZON, AG y ANT val (0.32–0.42). Esto es compatible con:
  - nieve demasiado oscura;
  - poca nieve o ausente en el día (sección 3);
  - mezcla diaria de superficies;
  - partición de fase o forzante.

  Las observaciones actuales no permiten separar estas causas (sin SWE ni capas; NOTA_v4 §5.4).

## 5. Distinciones de NOTA_v3 / NOTA_v4 (sin cambios)
1. "No visible en la media diaria" no equivale a ausencia de depósito.
2. Nieve simulada ausente con la superficie observada todavía clara es compatible con persistencia insuficiente, pero no identifica la causa. Las cifras se dan por soporte (sección 3).
3. La nevada exportada por TropSEB es la masa liberada del buffer F5 (sección 1).
4. La cantidad de nieve no puede evaluarse directamente con las observaciones actuales.

No se autoriza ninguna corrida nueva por este diagnóstico. Las "siguientes opciones" de NOTA_v3 siguen sin ejecutar.
