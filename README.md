# COGP — Evolución e interpretabilidad de pipelines de procesamiento de imágenes

Proyecto 3 de EL7037 Computación Evolutiva (FCFM, Universidad de Chile, 2026).
Reimplementa COGP (Bi, Xue y Zhang, CEC 2019): programación genética con
operadores convolucionales que construye features para un SVM lineal. La
pregunta es **qué operadores emergen** según el dataset, comparando conjuntos de
primitivas: A (completo), B (bordes), C (textura), D (restringido) y variantes
(B1, C1, Aw, Dw, E, H, multiobjetivo A_mo / B1_mo / C1_mo, control A_nsga).

- Informe final: [`informe/main.pdf`](informe/main.pdf) (fuente LaTeX en `informe/`).
- Resultados por corrida: `results/<estrategia>/<dataset>/seed_XX/metrics.json`.
- Resúmenes: `results/summary_{runs,strategy}.csv`, `results/stats_<DS>.csv`.

## Resultados finales

Test medio (%) de COGP (todas las estrategias), CNN-5 y SVM lineal sobre píxeles.

| Dataset | Píxeles + SVM | CNN-5 | COGP | CV − test (COGP) | Lectura |
|---|---|---|---|---|---|
| FEI_1 | 94.0 | 95.2 | 95.0 | +2.8 | empate en el techo |
| JAFFE | 93.2 | 91.9 | 91.5 | −5.6 | empate en el techo |
| KTH-TIPS | 41.2 | 72.7 (elegida por CV) | 81.9 (B 85.9, C 85.9, A 79.4) | +5.3 | COGP gana |
| JAFFE_SI (personas separadas) | 37.5 | 57.9 | 40.7 | +20.0 | COGP pierde (sobreajuste) |

Corridas: 7 semillas en los experimentos originales (1-5, 7, 13) y 3-5 en los
nuevos; 50 generaciones, población 500. CNN-5 con 30 semillas. Tests entre
estrategias: Wilcoxon rank-sum no pareado con corrección de Holm.

Hallazgos principales:
- Ninguna estrategia gana en test en FEI_1 ni JAFFE; en el CV de JAFFE, C/C1/D > B/B1.
- En KTH, bordes (B) y textura (C) empatan y ambas superan a A por ~5 pp; el
  conjunto restringido cuesta ~7 pp en KTH, pero no en caras.
- La complejidad no predice la accuracy (Spearman tamaño~test ≈ 0.1).
- Multiobjetivo (A_mo): árboles de 12-28 nodos con el mismo test que A (36-62 nodos).
- Transferencia asimétrica: JAFFE → FEI_1 funciona; FEI_1 → JAFFE se degrada.
- JAFFE_SI: el fitness se sobreajusta a las personas de train (CV 60 vs test 41);
  simplificar el árbol no reduce la brecha (`analysis/sobreajuste_cv.py`).
- COGP usa 500-15.000 parámetros contra 1,6-7,3 M de la CNN-5.

Detalle y figuras en el informe y en `results/` (`metricas_todas.png`,
`critica1_*.png`, `critica2_cnn_kth.png`, `diversidad_estructural.png`,
`transferencia_matriz_test.png`, `mo_*.png`, `parametros_por_metodo.png`).

## Datos y licencias

| Dataset | En el repo | Cómo obtenerlo |
|---|---|---|
| FEI_1 | sí (`data/FEI_1/`, tal como viene en el código original de COGP) | — |
| JAFFE / JAFFE_SI | **no**: su licencia prohíbe redistribuirlo | Pedirlo en <https://zenodo.org/records/3451524>, copiar los `.tiff` a `data/JAFFE/` y correr `scripts/prepare_jaffe.py` (JAFFE_SI: `--por-persona --seed 1 --n-test-posers 3`) |
| KTH-TIPS | **no** | Descargar KTH-TIPS en <https://www.csc.kth.se/cvap/databases/kth-tips/>, copiar a `data/KTH_raw/` y correr `scripts/prepare_kth.py` |

Las figuras que muestran imágenes de JAFFE se generan en `results_local/` y no
se versionan; `informe/img/p/ds_jaffe*.png` tampoco (compilar el informe en
local requiere generarlas). Los resultados (`metrics.json`, árboles, CSV) no
contienen imágenes.

Si usan los datasets, citen: Lyons, Kamachi y Gyoba (1998) para JAFFE; Thomaz
para FEI; Fritz, Hayman, Caputo y Eklundh para KTH-TIPS
(referencias completas en `informe/library.bib`).

## Créditos

El núcleo evolutivo (`src/evalGP.py`, `gp_tree.py`, `gp_restrict.py`,
`strongGPDataType.py`, `FEVal_norm_fast.py`, `saveFile2.py`, parte de
`functionSet.py`) proviene del código publicado por Ying Bi para el paper; el
historial de este repo parte de esos commits. Si usan el código, citen:

```bibtex
@inproceedings{bi2019evolutionary,
  title     = {An Evolutionary Deep Learning Approach Using Genetic Programming
               with Convolution Operators for Image Classification},
  author    = {Bi, Ying and Xue, Bing and Zhang, Mengjie},
  booktitle = {2019 IEEE Congress on Evolutionary Computation (CEC)},
  pages     = {3197--3204},
  year      = {2019},
  doi       = {10.1109/CEC.2019.8790151}
}
```

## Notas metodológicas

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
- Antes de mezclar corridas de dos PC, comparar los
  hashes (`Get-FileHash data\<DATASET>\*.npy`).
- `run.py` usa 50 generaciones por defecto desde el 2026-10-16 (antes 35).
- Experimentos nuevos (desde el Avance 3): **3 semillas (1, 2, 3)**.

## Reproducir

```powershell
git clone https://github.com/PhillipeJoos/COGP_EL7037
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

# barridos (ajustar --workers a los núcleos físicos)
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

## Estructura

```
COGP_Project/
├── data/                        # .npy: FEI_1 en git; JAFFE y KTH se generan en local
│   ├── FEI_1/ f1_train_data.npy, f1_train_label.npy, f1_test_*.npy
│   └── JAFFE/ ...
├── src/
│   ├── functionSet.py           # operadores base + bordes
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
