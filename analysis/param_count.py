#!/usr/bin/env python3
"""
Número de parámetros de los árboles de COGP comparado con la CNN-5
(feedback del Avance 4: "¿cuántos parámetros tiene el árbol?").

Por cada corrida se cuenta en su mejor árbol (metrics.json):
  - nodos: tamaño del árbol (decisiones estructurales, no son parámetros numéricos).
  - pesos_filtros: pesos de todos los filtros de Conv (3x3 = 9, 5x5 = 25, 7x7 = 49).
  - escalares: el resto de las constantes numéricas (pesos de Mix/M_Add/M_Sub,
    tamaños de pooling, theta y lado de Gabor/LocalVar).
  - param_arbol = pesos_filtros + escalares (lo que la evolución ajusta).
  - param_svm: el LinearSVC entrenado encima, n_features x K + K, con K = 1 si
    hay 2 clases (un solo hiperplano) y K = n_clases si hay más (one-vs-rest).
  - param_total = param_arbol + param_svm. Es lo comparable con la CNN, que
    incluye su clasificador.

La CNN-5 se cuenta con la misma arquitectura de scripts/cnn_baseline.py.
Solo lee metrics.json; corre en segundos.

Uso:
    python analysis/param_count.py
"""

import glob
import json
import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
sys.path.insert(0, os.path.join(ROOT, "src"))

import datasets  # noqa: E402


def es_numero(texto):
    try:
        float(texto)
        return True
    except ValueError:
        return False


def params_cnn5(alto, ancho, n_clases):
    """Misma arquitectura que CNN5 en scripts/cnn_baseline.py."""
    conv1 = 1 * 32 * 9 + 32
    conv2 = 32 * 64 * 9 + 64
    plano = 64 * ((alto - 4) // 2) * ((ancho - 4) // 2)
    return conv1 + conv2 + plano * 128 + 128 + 128 * n_clases + n_clases


def contar(m):
    b = m["best_tree"]
    filtros = escalares = 0
    for nombre, aridad in zip(b["nodes"], b["arities"]):
        if aridad:
            continue
        if nombre.startswith("["):
            filtros += len(json.loads(nombre))
        elif es_numero(nombre):
            escalares += 1
    k = datasets.DATASETS[m["dataset"]]["n_classes"]
    k_svm = 1 if k == 2 else k
    svm = m["n_features"] * k_svm + k_svm
    return {"strategy": m["strategy"], "dataset": m["dataset"], "seed": m["seed"],
            "nodos": b["size"], "pesos_filtros": filtros, "escalares": escalares,
            "param_arbol": filtros + escalares, "n_features": m["n_features"],
            "param_svm": svm, "param_total": filtros + escalares + svm,
            "test_accuracy": m["test_accuracy"]}


def main():
    filas = []
    for ruta in sorted(glob.glob(os.path.join(RESULTS, "*", "*", "seed_*", "metrics.json"))):
        with open(ruta, encoding="utf-8") as f:
            m = json.load(f)
        if "best_tree" in m:
            filas.append(contar(m))
    df = pd.DataFrame(filas)
    df.to_csv(os.path.join(RESULTS, "param_count.csv"), index=False)

    cols = ["nodos", "pesos_filtros", "escalares", "param_arbol", "param_svm", "param_total"]
    t = df.groupby(["dataset", "strategy"])[cols].median().astype(int)
    t.insert(0, "n", df.groupby(["dataset", "strategy"]).size())
    print("=== Mediana por estrategia (mejor árbol de cada corrida) ===")
    print(t.to_string())

    print("\n=== CNN-5 (misma arquitectura que cnn_baseline.py) ===")
    for ds in sorted(df.dataset.unique()):
        cfg = datasets.DATASETS[ds]
        alto, ancho = cfg["image_size"]
        cnn = params_cnn5(alto, ancho, cfg["n_classes"])
        tot = df[df.dataset == ds].param_total
        print(f"  {ds:<9} {cnn:>10,} parámetros  | COGP total (mediana) {int(tot.median()):>7,}"
              f"  -> la CNN tiene {cnn / tot.median():,.0f} veces más")
    print(f"\nEscrito {os.path.join(RESULTS, 'param_count.csv')}")


if __name__ == "__main__":
    main()
