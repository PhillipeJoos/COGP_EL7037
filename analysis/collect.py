#!/usr/bin/env python3
"""
Recorre results/ y consolida todas las corridas en dos CSV:

    results/summary_runs.csv      una fila por corrida
    results/summary_strategy.csv  agregado por (estrategia, dataset)

Lee SOLO metrics.json, nunca los .pickle: los individuos de DEAP necesitan el
pset y las clases efímeras para deserializarse, y eso vuelve frágil cualquier
script de análisis. Por eso experiment.py guarda la lista de nodos en el JSON.

    python analysis/collect.py
"""

import glob
import json
import os

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")


def load_runs():
    filas = []
    for ruta in sorted(glob.glob(os.path.join(RESULTS, "*", "*", "seed_*", "metrics.json"))):
        with open(ruta, encoding="utf-8") as f:
            m = json.load(f)
        filas.append({
            "strategy": m["strategy"],
            "strategy_label": m.get("strategy_label", ""),
            "dataset": m["dataset"],
            "seed": m["seed"],
            "train_fitness": m["train_fitness"],
            "test_accuracy": m["test_accuracy"],
            "n_features": m["n_features"],
            "tree_size": m["best_tree"]["size"],
            "tree_depth": m["best_tree"]["depth"],
            "train_time_s": m["train_time_s"],
            "n_primitives": m["n_primitives"],
            "path": os.path.dirname(ruta),
        })
    if not filas:
        raise SystemExit(f"No encontré metrics.json bajo {RESULTS}")
    return pd.DataFrame(filas)


def main():
    df = load_runs()
    df.to_csv(os.path.join(RESULTS, "summary_runs.csv"), index=False)

    agg = (df.groupby(["strategy", "dataset"])
             .agg(n_runs=("seed", "count"),
                  test_mean=("test_accuracy", "mean"),
                  test_std=("test_accuracy", "std"),
                  test_max=("test_accuracy", "max"),
                  train_mean=("train_fitness", "mean"),
                  size_mean=("tree_size", "mean"),
                  depth_mean=("tree_depth", "mean"),
                  feats_mean=("n_features", "mean"),
                  time_mean_s=("train_time_s", "mean"))
             .round(3)
             .reset_index())
    agg.to_csv(os.path.join(RESULTS, "summary_strategy.csv"), index=False)

    print(agg.to_string(index=False))
    print(f"\nEscrito en {RESULTS}/summary_runs.csv y summary_strategy.csv")

    incompletas = df.groupby(["strategy", "dataset"]).size()
    pocas = incompletas[incompletas < 30]
    if len(pocas):
        print("\nOjo, con menos de 30 corridas (el test de Wilcoxon te va a quedar débil):")
        print(pocas.to_string())


if __name__ == "__main__":
    main()
