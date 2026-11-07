#!/usr/bin/env python3
"""
Clasificadores sobre píxeles crudos para cualquier dataset registrado: el
piso de referencia de la Tabla V del paper (SVM, KNN, LR), sin GP.

Dos configuraciones de SVM, porque el resultado depende mucho del escalado:
  - "paper": píxeles / 255, como reproduce el 90.00% del paper en FEI_1.
  - "COGP": MinMax por píxel ajustado en train, el mismo preprocesamiento que
    reciben las características de los árboles.

Si el dataset usa CV agrupada (JAFFE_SI), la CV de train también es por
persona. Escribe results/baselines/pixels.csv (una fila por dataset y método).

Uso:
    python scripts/pixel_baselines.py -d FEI_1 JAFFE JAFFE_SI KTH
"""

import argparse
import os
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import LinearSVC

warnings.filterwarnings("ignore", category=ConvergenceWarning)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

import datasets  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-d", "--datasets", nargs="+", default=["FEI_1", "JAFFE"])
    args = ap.parse_args()

    filas = []
    for nombre in args.datasets:
        x_tr, y_tr, x_te, y_te = datasets.load(nombre)
        g = datasets.load_groups(nombre)
        cv = GroupKFold(5) if g is not None else 5
        a, b = x_tr.reshape(len(x_tr), -1), x_te.reshape(len(x_te), -1)
        sc = MinMaxScaler().fit(a)
        variantes = {"paper (/255)": (a / 255.0, b / 255.0),
                     "COGP (MinMax)": (sc.transform(a), sc.transform(b))}
        modelos = {"LinearSVC": lambda: LinearSVC(random_state=0),
                   "KNN (k=1)": lambda: KNeighborsClassifier(n_neighbors=1),
                   "LR": lambda: LogisticRegression(max_iter=3000)}
        print(f"\n=== {nombre}: train {len(y_tr)}, test {len(y_te)}, "
              f"CV {'por persona' if g is not None else 'estratificada'} ===")
        for esc, (A, B) in variantes.items():
            for m, hacer in modelos.items():
                test = 100 * hacer().fit(A, y_tr).score(B, y_te)
                cvacc = 100 * cross_val_score(hacer(), A, y_tr, cv=cv, groups=g).mean()
                filas.append({"dataset": nombre, "escalado": esc, "metodo": m,
                              "cv": round(cvacc, 2), "test": round(test, 2)})
                print(f"  {esc:<14} {m:<10} CV {cvacc:6.2f}   test {test:6.2f}")

    os.makedirs(os.path.join(ROOT, "results", "baselines"), exist_ok=True)
    out = os.path.join(ROOT, "results", "baselines", "pixels.csv")
    nuevo = pd.DataFrame(filas)
    if os.path.exists(out):
        viejo = pd.read_csv(out)
        nuevo = pd.concat([viejo[~viejo.dataset.isin(args.datasets)], nuevo])
    nuevo.to_csv(out, index=False)
    print(f"\nEscrito {out}")


if __name__ == "__main__":
    main()
