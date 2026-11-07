# COGP — Evolución e interpretabilidad de pipelines de procesamiento de imágenes

Estructura del proyecto para comparar las estrategias A, B, B1, C, C1 y D sobre varios datasets.

## Estado del proyecto (2026-11-07)

### Corridas completas

Seis estrategias × dos datasets × 7 semillas (1-5, 7, 13), todas a 50
generaciones: 84 corridas. Más la CNN-5 con 30 semillas en ambos datasets.

| Dataset | Estrategia | Test (%) | Fitness CV (%) | Nodos |
|---|---|---|---|---|
| FEI_1 | A | 95.14 ± 2.27 | 97.33 ± 0.77 | 36.3 ± 12.4 |
| FEI_1 | B | 93.43 ± 0.98 | 98.19 ± 0.51 | 34.4 ± 6.5 |
| FEI_1 | B1 | 94.00 ± 2.31 | 97.05 ± 1.01 | 32.6 ± 10.1 |
| FEI_1 | C | 95.14 ± 2.27 | 97.52 ± 0.92 | 36.3 ± 19.1 |
| FEI_1 | C1 | 96.57 ± 1.51 | 97.62 ± 0.52 | 37.9 ± 11.4 |
| FEI_1 | D | 95.43 ± 3.41 | 98.67 ± 0.77 | 39.3 ± 11.4 |
| FEI_1 | CNN-5 (n=30) | 95.20 ± 1.79 | – | – |
| JAFFE | A | 91.39 ± 1.89 | 86.02 ± 2.60 | 62.1 ± 18.9 |
| JAFFE | B | 91.39 ± 2.71 | 82.96 ± 1.62 | 36.9 ± 10.9 |
| JAFFE | B1 | 91.98 ± 1.46 | 82.86 ± 1.60 | 42.4 ± 9.9 |
| JAFFE | C | 91.39 ± 1.04 | 87.14 ± 0.92 | 32.6 ± 8.9 |
| JAFFE | C1 | 91.78 ± 1.12 | 87.86 ± 1.75 | 41.4 ± 14.1 |
| JAFFE | D | 91.39 ± 1.30 | 87.86 ± 0.72 | 37.3 ± 7.3 |
| JAFFE | CNN-5 (n=30) | 91.87 ± 1.83 | – | – |

SVM lineal sobre píxeles: FEI_1 90.00 (configuración del paper) / 94.00
(pipeline de COGP con MinMax); JAFFE 93.15. Paper: FEI_1 COGP 94.60 ± 2.74,
CNN-5 95.40 ± 1.30; JAFFE (otro split) COGP 86.41 ± 3.14, CNN-5 90.96 ± 2.68.

### Hallazgos principales (Wilcoxon rank-sum al 5%, como el paper; Holm aparte)

- **Test:** sin diferencias en JAFFE (Kruskal p = 0.98). En FEI_1 la mayor es
  C1 > B (p = 0.005), que con las 15 comparaciones ya no sobrevive Holm
  (ajustado 0.074). CNN-5 > B en FEI_1; el resto no se distingue de la CNN.
- **Fitness de CV en JAFFE:** C, C1 y D (87–88%) > B y B1 (83%), p = 0.002–0.003,
  Holm 0.026–0.029. Es la única diferencia que sobrevive la corrección.
- **D (solo Root, MaxP y Conv)** iguala a todas en test y tiene el fitness de
  CV más alto en ambos datasets: quitar operadores no empeora.
- **Tamaño:** A crece mucho más en JAFFE (62 nodos vs 33–42); el tamaño no
  predice el test en ningún dataset.
- **Operadores:** la familia agregada se adopta en casi todas las corridas.
  Bordes restringidos a la entrada (B1) se usan menos que en B (18% vs 31% en
  FEI_1). En textura domina Gabor; sus parámetros cambian con el dataset
  (FEI_1: 7×7 y 45°; JAFFE: 5×5 y 0°/45°/135°). En D la convolución pasa a ser
  ~66% de los nodos.
- **Correcciones al Avance 2:** "B reduce la varianza" no se sostiene; la
  importancia de ramas medía sobre todo el tamaño de la rama (ver control al
  azar en `branch_importance_*.csv`).

### Decisiones tomadas (no cambiar sin conversarlo)

- Tests entre estrategias **no pareados** (`analysis/stats.py`): la misma
  semilla no da la misma población inicial con primitivas distintas.
- El núcleo evolutivo de A–D es el del repo original sin cambios, con sus
  particularidades (se declaran en la metodología, no se corrigen):
  - la mutación de subárbol puede generar árboles con `Root` anidados;
  - **la "mutación de efímeros" no hace nada**: `gp.mutEphemeral` de DEAP no
    reconoce los efímeros que crea `gp_tree.py` (copiado del original), así
    que ~20% de los hijos son copias. Los pesos de los filtros, n1/n2 y los
    tamaños de pooling nunca se ajustan: solo cambian por mutación de
    subárbol o cruzamiento;
  - `random_filters` usa `randint(-5, 5)`: pesos en -5..4, nunca 5 (el paper
    dice -5..5).
- JAFFE y KTH no van al repo. Antes de mezclar corridas de dos PC, comparar
  hashes (`Get-FileHash data\<DATASET>\*.npy`).
- `run.py` usa 50 generaciones por defecto desde el 2026-10-16 (antes 35).
- Experimentos nuevos (desde el Avance 3): **3 semillas (1, 2, 3)**.

### Feedback del Avance 3 y qué se implementó (2026-11-07)

| Feedback | Respuesta |
|---|---|
| Otro dataset, más complejo | KTH (texturas, 10 clases): A, B, C, D × 3 semillas con `--svm-primal` |
| Separar individuos en JAFFE | `JAFFE_SI`: 3 personas completas a test **y** fitness con CV agrupada por persona (`GroupKFold(5)`). Las 6 estrategias × 3 semillas |
| Menos semillas | 3 por experimento nuevo |
| Niveles jerárquicos (Av. 2) | Estrategia `H`: bordes solo sobre la imagen de entrada, textura solo sobre ese mapa de bordes, y su salida entra al resto del árbol. Nivel opcional. `operator_params.py` mide además si en `E` la textura aparece sobre bordes sin forzarlo |
| Bordes y textura a la vez | Estrategia `E` (35 primitivas) |
| Revisar pesos de la convolución | Estrategias `Aw` y `Dw` (= A y D) con filtros en -5..5 y una mutación que **sí** ajusta pesos (perturba 1–3 pesos en ±1). Los demás efímeros no se tocan, igual que en A/D. FEI_1 y JAFFE × 3 semillas. Más `analysis/conv_filters.py` |

Pisos de píxeles (`scripts/pixel_baselines.py`, LinearSVC, test):
FEI_1 90.0 / 94.0 (config. paper / pipeline COGP), JAFFE 93.2, **JAFFE_SI
45.3 / 37.5**, **KTH 41.2**. JAFFE_SI y KTH dejan margen real para ver
diferencias.

Hipótesis declaradas antes de correr:
- **KTH:** en textura se espera mayor adopción y beneficio de la familia de
  textura (C sobre B). Riesgo: COGP aplana mapas que dependen de la posición.
  Referencias del paper: COGP 78.49 ± 2.15, CNN-5 82.56, LBP+SVM 82.71.
- **JAFFE_SI:** sin "gemelos", el test debería caer mucho y las estrategias
  podrían separarse.
- **Aw/Dw:** si ajustar los pesos ayuda, Dw debería superar a D (D es ~66%
  convolución); la prueba de `conv_filters.py --azar` dice si los pesos
  evolucionados importan.

### Pendiente

1. **Correr los experimentos del Avance 3** (comandos abajo; prioridades en
   la página "Pruebas pendientes COGP"). Ninguno en el PC principal de
   Phillipe. Núcleo: Dw, E y H en FEI_1 y JAFFE; JAFFE_SI con A, B, C, D;
   KTH con B y C; CNN-5 en JAFFE_SI y KTH.
2. **Multiobjetivo (Bruhn) — implementado, falta correr.** Estrategias
   `A_mo`, `B1_mo` y `C1_mo` (mismo pset que A, B1 y C1). NSGA-II como en la
   Tarea 2: torneo binario por rango y crowding (`selTournamentDCD`),
   `varAnd` sin cambios y reemplazo (μ+λ) con `selNSGA2` (`eaNSGA2` en
   `evalGP.py`). Objetivos: accuracy de CV (max) y nº de nodos (min).
   Diferencia declarada: el reemplazo pasa de generacional con 1% de élite a
   (μ+λ). Individuo para test (criterio principal, fijado antes de correr):
   mayor accuracy de CV, desempate por menos nodos (= `hof[0]`). Se guardan
   además todo el frente final con el test de cada punto y los criterios
   `compact` (menos nodos con accuracy ≥ máx − 1 pp, `COGP_MO_DELTA`) y
   `knee`, en `metrics.json["multiobjective"]` y `pareto_front.pickle`.
   Control `A_nsga`: mismo bucle NSGA-II con un solo objetivo (accuracy).
   `A_mo` vs `A_nsga` aísla el objetivo de tamaño; `A_nsga` vs `A` aísla el
   cambio de algoritmo (torneo 7 + 1% élite -> torneo binario + μ+λ).
   Eliminación de duplicados en el espacio de objetivos en el reemplazo
   (`selNSGA2_sin_duplicados`): sin ella la población colapsaba en ~7
   generaciones a copias de 2-5 puntos (todos en el frente 1) y la búsqueda
   se detenía, tanto en `A_mo` como en `A_nsga`. Esas corridas quedan en
   `results_descartados/sin_dedup/` como evidencia. `pop_objetivos.jsonl`
   guarda los objetivos de la población por generación (evolución del frente).
   La población debe ser múltiplo de 4. Comparar con rank-sum contra A, B1 y
   C1, e hipervolumen entre las *_mo (referencia común, en el análisis).
3. **Opcionales:** `ramas_del_arbol` recursivo en `Root` anidados (afecta 5 de
   84 corridas); estrategia con bordes y textura juntos en la entrada.

### Comandos para seguir en otro PC

```powershell
git pull
pip install -r requirements.txt
$env:OMP_NUM_THREADS=1; $env:MKL_NUM_THREADS=1; $env:OPENBLAS_NUM_THREADS=1

# datasets locales: copiar los .tiff de JAFFE a data\JAFFE\ y KTH-TIPS a data\KTH_raw\
python scripts/prepare_jaffe.py
python scripts/prepare_jaffe.py --por-persona --seed 1 --n-test-posers 3
python scripts/prepare_kth.py
Get-FileHash data\KTH\kth_*_data.npy | Format-Table Hash, Path

# pruebas cortas (un par de minutos)
python run.py -s Aw Dw -d FEI_1 --seeds 1 --population 50 --generations 5 --out-root results_smoke
python run.py -s A -d JAFFE_SI --seeds 1 --population 50 --generations 5 --out-root results_smoke

# barridos (ajustar --workers a los núcleos físicos; repartir entre PCs)
python run.py -s A B B1 C C1 D -d JAFFE_SI --seeds "1-3" --workers 8   # ~15-20 h
python run.py -s Dw E H -d FEI_1 JAFFE --seeds "1-3" --workers 8      # ~12-18 h
python run.py -s A B C D -d KTH --seeds "1-3" --svm-primal --workers 8 # ~60 h

# baselines
python scripts/pixel_baselines.py -d FEI_1 JAFFE JAFFE_SI KTH
python scripts/cnn_baseline.py -d JAFFE_SI KTH --seeds "1-30"

# análisis (un solo hilo)
python analysis/collect.py
python analysis/stats.py -d JAFFE_SI --ref A
python analysis/stats.py -d KTH --ref A
python analysis/extract_hof.py; python analysis/family_usage_hof.py; python analysis/operator_params.py
python analysis/conv_filters.py --azar 20 -s A D Aw Dw -d FEI_1 JAFFE   # ~30 min
```

Figuras listas para la presentación en `results/`: `metricas_todas.png`,
`fitness_evolucion_todas_max.png`, `familias_todas_<dataset>_box_hof.png`,
`familias_<estrategia>_FEI_1_vs_JAFFE_hof.png`, `complejidad_*.png`,
`branch_importance_<dataset>.png`, `ramas_*_FEI_1_*.png`. Las figuras con
imágenes de JAFFE se generan en `results_local/` (fuera del repo).

## Estructura

```
COGP_Project/
├── data/                        # .npy, fuera de git (ver .gitignore)
│   ├── FEI_1/ f1_train_data.npy, f1_train_label.npy, f1_test_*.npy
│   └── JAFFE/ ...
├── src/
│   ├── functionSet.py           # (tuyo) operadores base + bordes
│   ├── functionSet_extra.py     # operadores de textura
│   ├── primitives.py            # catálogo único: nombre, tipos, tags
│   ├── strategies.py            # A, B, C, D como filtros sobre el catálogo
│   ├── datasets.py              # registro de datasets
│   ├── experiment.py            # UNA corrida = (estrategia, dataset, semilla)
│   ├── evalGP.py, gp_tree.py, gp_restrict.py, strongGPDataType.py,
│   └── FEVal_norm_fast.py, saveFile2.py     # del repo original
├── run.py                       # lanzador de barridos
├── analysis/
│   ├── collect.py               # results/ -> summary_runs.csv, summary_strategy.csv
│   ├── building_blocks_freq.py  # qué operadores emergen
│   ├── compare_strategies.py    # Wilcoxon pareado + costo
│   └── plot_tree.py             # dibuja el mejor individuo de una corrida
└── results/<estrategia>/<dataset>/seed_XX/
        metrics.json  hof.pickle  logbook.pickle  run.log  tree.png
```

Del repo original faltan por copiar a `src/`: `gp_tree.py`, `gp_restrict.py`,
`strongGPDataType.py`, `FEVal_norm_fast.py`. `COGP_main.py` queda reemplazado
por `experiment.py` y puede archivarse.

## Uso

```bash
# prueba rápida (5 generaciones, 50 individuos) para verificar que todo corre
python run.py -s A -d FEI_1 --seeds 1 --population 50 --generations 5 --backend serial

# barrido real (multiprocessing es el backend por defecto)
python run.py -s A B C D -d FEI_1 --seeds 1-30 --workers 8

# una semilla puntual
python run.py -s B -d FEI_1 --seeds 7 --workers 8

# análisis
python analysis/collect.py
python analysis/building_blocks_freq.py --plot
python analysis/compare_strategies.py -d FEI_1
python analysis/plot_tree.py results/B/FEI_1/seed_03
```

### Semillas

`--seeds 1-30` son 30 corridas independientes con semillas 1…30 (es lo que pide
el enunciado: múltiples ejecuciones independientes). Para una sola:
`--seeds 7`. También vale `--seeds 1 5 9` o `--seeds 1-10,20`.

`run.py` salta las corridas que ya tienen `metrics.json`, así que si se corta
el barrido basta con volver a lanzar el mismo comando.

## Correr en otro PC

```powershell
git pull                                   # rama rebuild
pip install -r requirements.txt            # Python 3.12
python run.py -s C C1 -d FEI_1 --seeds 1 --population 50 --generations 5 --out-root results_smoke   # prueba, ~1 min
```

Barrido de C y C1 en FEI_1 (PowerShell; `--workers` = núcleos físicos del PC):

```powershell
$env:OMP_NUM_THREADS=1; $env:MKL_NUM_THREADS=1; $env:OPENBLAS_NUM_THREADS=1
python run.py -s C C1 -d FEI_1 --seeds "1-5,7,13" --workers 6
```

- Las tres variables dejan un hilo de álgebra lineal por proceso; el
  paralelismo lo da `--workers`. No quitarlas.
- Si se corta, relanzar el mismo comando: salta las corridas con
  `metrics.json` y continúa la que quedó a medias desde su `checkpoint.pickle`.
- Las corridas de distintos PC se juntan copiando
  `results/<estrategia>/<dataset>/seed_XX/`, siempre que todos usen el mismo
  commit y las versiones de `requirements.txt`.

JAFFE no está en el repo (la licencia prohíbe redistribuirlo). En cada PC:
copiar los 213 `.tiff` a `data/JAFFE/` y generar los `.npy`:

```powershell
python scripts/prepare_jaffe.py                                         # JAFFE, 140/73
python scripts/prepare_jaffe.py --por-persona --seed 1 --n-test-posers 3   # JAFFE_SI, 149/64
python scripts/diagnose_split.py        # debe dar SVM píxeles 93.15% y 85.53 ± 4.78%
Get-FileHash data\JAFFE\*.npy | Format-Table Hash, Path
```

Los hashes deben empezar con `8EFF1360CEB050AE` (`jaffe_train_data.npy`),
`F6E94B847033FE75` (`jaffe_train_label.npy`), `6AA6D8C375537789`
(`jaffe_test_data.npy`) y `E1C32C915DDD4767` (`jaffe_test_label.npy`). Si no
coinciden, las corridas de ese PC no son pareadas con las de A.

## Baseline CNN-5

`scripts/cnn_baseline.py` entrena la CNN-5 del paper (2 conv, 1 max-pooling,
2 densas) sobre los mismos splits y escribe
`results/baselines/cnn5_<dataset>.csv`. Requiere PyTorch (`pip install torch`).
El paper no da nº de filtros ni optimizador; los valores usados están en el
encabezado del script.

```powershell
python scripts/cnn_baseline.py -d FEI_1 JAFFE                  # semillas 1-5,7,13 (~25 min)
python scripts/cnn_baseline.py -d FEI_1 JAFFE --seeds "1-30"   # como el paper (~2 h)
```

## Estrategias

| | Primitivas | Descripción |
|---|---|---|
| A | 19 | Conjunto original de COGP |
| B | 27 | A + bordes (Sobel, Laplace, Prewitt, Diagonal) en cualquier capa |
| B1 | 23 | A + los 4 bordes solo sobre la imagen de entrada |
| C | 27 | A + textura (LBP, DoG, Gabor, LocalVar) en cualquier capa |
| C1 | 23 | A + los 4 de textura solo sobre la imagen de entrada |
| D | 5 | Solo Root2-4, MaxP, Conv |
| Aw | 19 | A con pesos de convolución v2 (-5..5 y mutación de ajuste fino) |
| Dw | 5 | D con pesos de convolución v2 |
| E | 35 | A + bordes + textura en cualquier capa: qué familia se adopta cuando compiten |
| H | 27 | A + jerarquía opcional imagen → bordes → textura (tipo `edgeImage`; orden forzado) |

`Gabor` evoluciona su orientación (0, 45, 90, 135°) y el lado de su kernel
(5, 7, 9); `LocalVar`, el lado de su ventana (5, 7, 9).

## Agregar una estrategia

Editar `src/strategies.py`:

```python
"E": {
    "label": "Bordes sin convolución aprendida",
    "include_tags": ["core", "edge"],
    "exclude": ["ConvF"],
    "description": "...",
},
```

`primitives.validate()` comprueba antes de correr que el pset siga siendo
cerrado (que exista camino de `filterData` a `histdata`). Si recortas de más,
falla en segundos en vez de después de dos horas de evolución.

## Agregar un dataset

1. Dejar los cuatro `.npy` en `data/<NOMBRE>/`, en escala de grises, shape `(N, H, W)`.
2. Agregar la entrada en `DATASETS` de `src/datasets.py`.
3. `python run.py -s A -d <NOMBRE> --seeds 1 --population 50 --generations 5 --backend serial`

## Agregar un operador

1. Escribirlo en `functionSet_extra.py` (2D → 2D, sin NaN/Inf).
2. Agregar la línea al `CATALOG` de `primitives.py` con su tag.
3. Si corresponde, sumar el nombre a `FAMILIAS` en `building_blocks_freq.py`.

## Dependencias

```
deap numpy scipy scikit-learn scikit-image pillow pandas matplotlib networkx
# scoop es opcional: solo si usas --backend scoop (no funciona bien en Windows)
```
