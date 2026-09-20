#!/usr/bin/env python3
"""
¿Qué operadores emergen? — el análisis central de la propuesta del proyecto.

Calcula, por (estrategia, dataset):
  - frecuencia de uso: cuántos nodos de cada tipo aparecen en promedio
  - tasa de adopción: en qué fracción de las corridas aparece al menos una vez
  - enriquecimiento: uso relativo a la disponibilidad del operador en el pset

La tasa de adopción es la métrica honesta: un operador puede aparecer mucho en
una corrida afortunada y en ninguna otra. Reporta ambas.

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

# Familias para agrupar el reporte (mismos tags que src/primitives.py)
FAMILIAS = {
    "root": ["Root1", "Root2", "Root3", "Root4"],
    "pool": ["MaxP", "MaxPF", "ZMaxPF"],
    "conv": ["Conv", "ConvF"],
    "agg": ["M_Add", "M_Sub", "Mix_AddF", "Mix_SubF"],
    "rescale": ["Abs", "AbsF", "Sqrt", "SqrtF", "Relu", "ReluF"],
    "edge": ["SobelFilter", "SobelFilterF", "LaplaceFilter", "LaplaceFilterF",
             "PrewittFilter", "PrewittFilterF", "DiagonalFilter", "DiagonalFilterF"],
    "texture": ["Gauss1", "Gauss1F", "Gauss2", "Gauss2F", "Median3", "Median3F",
                "Gabor", "GaborF", "LBP", "LBPF", "LocalVar", "LocalVarF",
                "GradMag", "GradMagF"],
}
FAMILIA_DE = {n: f for f, ns in FAMILIAS.items() for n in ns}


def load():
    corridas = []
    for ruta in sorted(glob.glob(os.path.join(RESULTS, "*", "*", "seed_*", "metrics.json"))):
        with open(ruta) as f:
            corridas.append(json.load(f))
    if not corridas:
        raise SystemExit(f"No encontré metrics.json bajo {RESULTS}")
    return corridas


def tabla_operadores(corridas):
    filas = []
    for m in corridas:
        cuentas = Counter(m["best_tree"]["node_counts"])
        total = sum(cuentas.values())
        disponibles = set(m["primitives"])
        for op in disponibles:
            filas.append({
                "strategy": m["strategy"],
                "dataset": m["dataset"],
                "seed": m["seed"],
                "operator": op,
                "family": FAMILIA_DE.get(op, "otro"),
                "count": cuentas.get(op, 0),
                "share": cuentas.get(op, 0) / total if total else 0.0,
                "used": int(cuentas.get(op, 0) > 0),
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
                     n_runs=("seed", "count"))
                .round(3).reset_index()
                .sort_values(["strategy", "dataset", "mean_share"], ascending=[True, True, False]))
    por_op.to_csv(os.path.join(RESULTS, "operator_usage.csv"), index=False)

    por_fam = (df.groupby(["strategy", "dataset", "family"])
                 .agg(mean_share=("share", "mean"))
                 .round(3).reset_index()
                 .pivot_table(index=["strategy", "dataset"], columns="family",
                              values="mean_share", fill_value=0.0))
    por_fam.to_csv(os.path.join(RESULTS, "family_usage.csv"))

    print("Uso promedio por familia (fracción de nodos del mejor individuo):\n")
    print(por_fam.to_string())
    print(f"\nDetalle por operador en {RESULTS}/operator_usage.csv")

    if args.plot:
        import matplotlib.pyplot as plt
        ax = por_fam.plot(kind="bar", stacked=True, figsize=(10, 5))
        ax.set_ylabel("fracción de nodos")
        ax.set_title("Composición de los mejores individuos por estrategia")
        plt.tight_layout()
        destino = os.path.join(RESULTS, "family_usage.png")
        plt.savefig(destino, dpi=200)
        print(f"Figura en {destino}")


if __name__ == "__main__":
    main()
