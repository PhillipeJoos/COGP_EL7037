# COGP — Evolución e interpretabilidad de pipelines de procesamiento de imágenes

Estructura del proyecto para comparar las estrategias A–D sobre varios datasets.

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
