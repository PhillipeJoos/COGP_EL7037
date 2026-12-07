#!/usr/bin/env python3
"""
Transferencia entre datasets: ¿sirve en un dataset el árbol evolucionado en otro?

Para cada corrida del dataset ORIGEN se toma su mejor árbol tal cual (misma
estructura y mismos filtros), se usa como extractor de características en el
dataset DESTINO y solo se reentrena el clasificador (MinMax + LinearSVC, igual
que en la evolución). Se compara con:

  - el árbol NATIVO de la misma estrategia, evolucionado en destino;
  - LinearSVC sobre píxeles crudos (sin extractor).

Cada destino se evalúa con su propio protocolo, el mismo de la evolución:
  - JAFFE_SI: CV con GroupKFold(5) por persona;
  - KTH: LinearSVC(dual=False) (mismo modelo, converge más rápido);
  - resto: 5 folds y LinearSVC por defecto.

Pares excluidos por defecto: JAFFE <-> JAFFE_SI. Son las mismas 213 imágenes
repartidas distinto, así que el árbol de un lado ya "vio" en su evolución
imágenes que el otro tiene en test (fuga). Se pueden forzar con --incluir-fuga.

Los árboles no dependen del tamaño de la imagen; si alguno falla en un
destino (p. ej. un pooling que deja la imagen en 0x0), queda registrado con
test vacío y el error en la columna 'error'.

Uso:
    python analysis/transfer.py                         # 4 datasets, en serie
    python analysis/transfer.py --workers 8             # en paralelo
    python analysis/transfer.py --reanudar --workers 8  # salta lo ya calculado
    python analysis/transfer.py --strategies A B C --datasets FEI_1 KTH
"""

import argparse
import glob
import json
import os
import pickle
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
from sklearn import preprocessing
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.svm import LinearSVC

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
SALIDA = os.path.join(RESULTS, "transfer.csv")
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import datasets                          # noqa: E402

warnings.filterwarnings("ignore", category=ConvergenceWarning)

FUGA = {frozenset({"JAFFE", "JAFFE_SI"})}
COLUMNAS = ["strategy", "origen", "destino", "seed", "cv", "test", "n_features", "error"]

# Caché por proceso: cada worker carga los datasets una sola vez.
_DATOS = {}


def datos_de(nombre):
    if nombre not in _DATOS:
        _DATOS[nombre] = (datasets.load(nombre), datasets.load_groups(nombre))
    return _DATOS[nombre]


def svm(destino):
    # KTH se evolucionó con --svm-primal: LinearSVC(dual=False).
    return LinearSVC(random_state=0, dual=False) if destino == "KTH" else LinearSVC(random_state=0)


def evaluar(extraer, destino):
    """(fitness de CV en train, accuracy de test, nº de features) con el
    protocolo que usó la evolución en el dataset destino."""
    (x_tr, y_tr, x_te, y_te), grupos = datos_de(destino)
    f_tr = np.asarray([np.ravel(extraer(im)) for im in x_tr], dtype=float)
    f_te = np.asarray([np.ravel(extraer(im)) for im in x_te], dtype=float)
    sc = preprocessing.MinMaxScaler().fit(f_tr)
    a, b = sc.transform(f_tr), sc.transform(f_te)
    cv_split = GroupKFold(n_splits=5) if grupos is not None else 5
    cv = 100 * cross_val_score(svm(destino), a, y_tr, cv=cv_split, groups=grupos).mean()
    test = 100 * svm(destino).fit(a, y_tr).score(b, y_te)
    return round(cv, 2), round(test, 2), f_tr.shape[1]


def tarea(estrategia, origen, seed, destinos):
    """Un árbol (estrategia, origen, semilla) evaluado en todos sus destinos.
    Va a nivel de módulo para que ProcessPoolExecutor lo pueda enviar."""
    import branch_importance as bi       # se importa en cada worker
    _pset, toolbox = bi.pset_toolbox_de(estrategia)
    run = os.path.join(RESULTS, estrategia, origen, f"seed_{seed:02d}")
    with open(os.path.join(run, "hof.pickle"), "rb") as f:
        func = toolbox.compile(expr=pickle.load(f)[0])
    filas = []
    for destino in destinos:
        fila = {"strategy": estrategia, "origen": origen, "destino": destino, "seed": seed,
                "cv": np.nan, "test": np.nan, "n_features": np.nan, "error": ""}
        try:
            fila["cv"], fila["test"], fila["n_features"] = evaluar(func, destino)
        except Exception as e:           # árbol que no aplica a ese destino
            fila["error"] = f"{type(e).__name__}: {e}"[:200]
        filas.append(fila)
    return filas


def semillas(estrategia, dataset):
    rutas = glob.glob(os.path.join(RESULTS, estrategia, dataset, "seed_*", "hof.pickle"))
    return sorted(int(os.path.basename(os.path.dirname(r)).replace("seed_", "")) for r in rutas)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--strategies", nargs="+", default=["A", "B", "B1", "C", "C1", "D", "Dw"])
    ap.add_argument("--datasets", nargs="+", default=["FEI_1", "JAFFE", "JAFFE_SI", "KTH"])
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--reanudar", action="store_true",
                    help="conserva transfer.csv y salta los árboles ya evaluados")
    ap.add_argument("--incluir-fuga", action="store_true",
                    help="evalúa también JAFFE <-> JAFFE_SI (comparten imágenes)")
    args = ap.parse_args()

    previo = pd.DataFrame(columns=COLUMNAS)
    if args.reanudar and os.path.exists(SALIDA):
        previo = pd.read_csv(SALIDA)
        if "error" not in previo:
            previo["error"] = ""
        print(f"Reanudando: {len(previo)} filas ya calculadas")

    filas = previo.to_dict("records")
    hechos = {(r["strategy"], r["origen"], int(r["seed"])) for r in filas}

    # Línea base: píxeles crudos en cada destino, con el mismo protocolo.
    for d in args.datasets:
        if ("pixeles", d, 0) in hechos:
            continue
        cv, test, n = evaluar(lambda im: im, d)
        print(f"Píxeles crudos en {d}: CV {cv}  test {test}  ({n} features)")
        filas.append({"strategy": "pixeles", "origen": d, "destino": d, "seed": 0,
                      "cv": cv, "test": test, "n_features": n, "error": ""})

    # Lista de tareas: un árbol por (estrategia, origen, semilla).
    tareas = []
    for s in args.strategies:
        for origen in args.datasets:
            destinos = [d for d in args.datasets
                        if args.incluir_fuga or frozenset({origen, d}) not in FUGA]
            for seed in semillas(s, origen):
                if (s, origen, seed) not in hechos:
                    tareas.append((s, origen, seed, destinos))
    print(f"{len(tareas)} árboles por evaluar con {args.workers} proceso(s)")

    def guardar():
        pd.DataFrame(filas, columns=COLUMNAS).to_csv(SALIDA, index=False)

    t0 = time.time()
    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futuros = {ex.submit(tarea, *t): t for t in tareas}
            for k, fut in enumerate(as_completed(futuros), 1):
                s, origen, seed, _ = futuros[fut]
                filas.extend(fut.result())
                guardar()                # deja el avance en disco por si se corta
                print(f"  [{k}/{len(tareas)}] {s} {origen} seed {seed}  "
                      f"({time.time() - t0:.0f} s)")
    else:
        for k, t in enumerate(tareas, 1):
            filas.extend(tarea(*t))
            guardar()
            print(f"  [{k}/{len(tareas)}] {t[0]} {t[1]} seed {t[2]}  ({time.time() - t0:.0f} s)")
    guardar()

    df = pd.DataFrame(filas, columns=COLUMNAS)

    # Chequeo: el árbol nativo debe reproducir el test guardado en metrics.json.
    for _, r in df[(df.origen == df.destino) & (df.strategy != "pixeles")].iterrows():
        ruta = os.path.join(RESULTS, r.strategy, r.origen, f"seed_{int(r.seed):02d}",
                            "metrics.json")
        with open(ruta, encoding="utf-8") as f:
            guardado = json.load(f)["test_accuracy"]
        if pd.isna(r.test) or abs(guardado - r.test) > 0.01:
            print(f"  OJO: {r.strategy}/{r.origen}/seed {int(r.seed)} nativo da {r.test}, "
                  f"metrics.json dice {guardado}")

    fallos = df[df.error.fillna("") != ""]
    if len(fallos):
        print(f"\n{len(fallos)} evaluaciones fallaron (árbol no aplicable al destino):")
        print(fallos.groupby(["origen", "destino"]).size().to_string())

    arb = df[(df.strategy != "pixeles") & df.test.notna()].copy()
    arb["tipo"] = np.where(arb.origen == arb.destino, "nativo", "transferido")
    print("\n=== Test medio ± std entre semillas, por destino y origen ===")
    t = arb.groupby(["destino", "strategy", "origen"]).test.agg(["count", "mean", "std"]).round(2)
    print(t.to_string())
    print(f"\nEscrito {SALIDA}")


if __name__ == "__main__":
    main()
