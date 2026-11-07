#!/usr/bin/env python3
"""
¿Qué operadores emergen? — el análisis central de la propuesta del proyecto.

Dos correcciones importantes respecto de la primera versión:

1. El denominador son los NODOS INTERNOS (aridad > 0), no todos los nodos.
   Los terminales (Image0, 0.253, "4", las listas de filtros) son la mitad
   del árbol y al incluirlos todas las fracciones quedan aplastadas y no
   comparables entre estrategias que usan distinta cantidad de terminales.

2. La fracción por familia se agrega SUMANDO dentro de cada corrida y recién
   después se promedia entre corridas. Promediar directamente las fracciones
   de cada operador da un promedio de promedios que no suma 1 y subestima las
   familias con muchos operadores.

Métricas que reporta:
  - mean_share      : fracción de nodos internos del mejor individuo
  - adoption_rate   : fracción de corridas donde el operador aparece ≥1 vez
  - availability    : en cuántas corridas el operador estaba en el pset
  - enrichment      : mean_share observado / share esperado si la elección
                      fuera uniforme entre los operadores disponibles

    python analysis/building_blocks_freq.py [--plot]
"""

import argparse
import glob
import json
import os
from collections import Counter

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")

FAMILIAS = {
    "root": ["Root1", "Root2", "Root3", "Root4"],
    "pool": ["MaxP", "MaxPF", "ZMaxPF"],
    "conv": ["Conv", "ConvF"],
    "agg": ["M_Add", "M_Sub", "Mix_AddF", "Mix_SubF"],
    "rescale": ["Abs", "AbsF", "Sqrt", "SqrtF", "Relu", "ReluF"],
    "edge": ["SobelFilter", "SobelFilterF", "LaplaceFilter", "LaplaceFilterF",
             "PrewittFilter", "PrewittFilterF", "DiagonalFilter", "DiagonalFilterF",
             "SobelIn", "LaplaceIn", "PrewittIn", "DiagonalIn",
             "SobelH", "LaplaceH", "PrewittH", "DiagonalH"],
    "texture": ["LBP", "LBPF", "DoG", "DoGF", "LocalVar", "LocalVarF", "Gabor", "GaborF",
                "LBPIn", "DoGIn", "LocalVarIn", "GaborIn",
                "LBPH", "DoGH", "LocalVarH", "GaborH"],
}
FAMILIA_DE = {n: f for f, ns in FAMILIAS.items() for n in ns}


def load():
    corridas = []
    for ruta in sorted(glob.glob(os.path.join(RESULTS, "*", "*", "seed_*", "metrics.json"))):
        with open(ruta, encoding="utf-8") as f:
            corridas.append(json.load(f))
    if not corridas:
        raise SystemExit(f"No encontré metrics.json bajo {RESULTS}")
    return corridas


def internal_counts(m):
    """Cuenta solo los nodos con aridad > 0 (funciones, no terminales)."""
    arbol = m["best_tree"]
    nombres, aridades = arbol["nodes"], arbol["arities"]
    return Counter(n for n, a in zip(nombres, aridades) if a > 0)


def tabla_operadores(corridas):
    filas = []
    for m in corridas:
        cuentas = internal_counts(m)
        total = sum(cuentas.values())
        disponibles = list(m["primitives"])
        for op in disponibles:
            c = cuentas.get(op, 0)
            filas.append({
                "strategy": m["strategy"],
                "dataset": m["dataset"],
                "seed": m["seed"],
                "operator": op,
                "family": FAMILIA_DE.get(op, "otro"),
                "count": c,
                "share": c / total if total else 0.0,
                "used": int(c > 0),
                "uniform_share": 1.0 / len(disponibles),
                "internal_nodes": total,
            })
    return pd.DataFrame(filas)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plot", action="store_true")
    args = ap.parse_args()

    df = tabla_operadores(load())

    por_op = (df.groupby(["strategy", "dataset", "operator", "family"])
                .agg(mean_count=("count", "mean"),
                     mean_share=("share", "mean"),
                     adoption_rate=("used", "mean"),
                     uniform_share=("uniform_share", "mean"),
                     n_runs=("seed", "count"))
                .reset_index())
    por_op["enrichment"] = (por_op["mean_share"] / por_op["uniform_share"]).round(2)
    por_op = por_op.round(3).sort_values(
        ["strategy", "dataset", "mean_share"], ascending=[True, True, False])
    por_op.to_csv(os.path.join(RESULTS, "operator_usage.csv"), index=False)

    # Por familia: primero sumar dentro de cada corrida, después promediar.
    # Se guarda tanto el promedio (family_usage.csv, para tablas/stacked bar)
    # como el detalle por semilla (family_usage_by_run.csv), que es lo que
    # necesitas para un gráfico de barras con error o un boxplot honesto.
    por_corrida = (df.groupby(["strategy", "dataset", "seed", "family"])["share"]
                     .sum().reset_index())
    por_corrida.to_csv(os.path.join(RESULTS, "family_usage_by_run.csv"), index=False)

    por_fam = (por_corrida.groupby(["strategy", "dataset", "family"])["share"]
                          .mean().round(3).reset_index()
                          .pivot_table(index=["strategy", "dataset"],
                                       columns="family", values="share", fill_value=0.0))
    por_fam.to_csv(os.path.join(RESULTS, "family_usage.csv"))

    print("Uso por familia (fracción de NODOS INTERNOS del mejor individuo):\n")
    print(por_fam.to_string())
    print("\nTop 5 operadores por estrategia (enrichment = uso / uso esperado uniforme):\n")
    for (s, d), g in por_op.groupby(["strategy", "dataset"]):
        top = g.head(5)[["operator", "mean_share", "adoption_rate", "enrichment"]]
        print(f"--- {s} / {d} ---")
        print(top.to_string(index=False))
        print()
    print(f"Detalle en {RESULTS}/operator_usage.csv")

    if args.plot:
        import matplotlib.pyplot as plt
        ax = por_fam.plot(kind="bar", stacked=True, figsize=(10, 5))
        ax.set_ylabel("fracción de nodos internos")
        ax.set_title("Composición de los mejores individuos por estrategia")
        plt.tight_layout()
        destino = os.path.join(RESULTS, "family_usage.png")
        plt.savefig(destino, dpi=200)
        print(f"Figura en {destino}")


if __name__ == "__main__":
    main()
