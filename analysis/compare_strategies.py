#!/usr/bin/env python3
"""
Compara estrategias sobre un mismo dataset.

Usa Wilcoxon rank-sum (no pareado) al 5%, que es el test del paper original.
No se parea por semilla: con conjuntos de primitivas distintos, la misma
semilla genera poblaciones iniciales distintas en cada estrategia, así que
las corridas son muestras independientes. Para el análisis completo (Holm,
Kruskal-Wallis, varianzas) usar analysis/stats.py.

Reporta además el costo: precisión sola no responde la pregunta del proyecto.

    python analysis/compare_strategies.py -d FEI_1
    python analysis/compare_strategies.py -d FEI_1 --metric train_fitness
"""

import argparse
import itertools
import os

import pandas as pd
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-d", "--dataset", default=None)
    ap.add_argument("--metric", default="test_accuracy",
                    choices=["test_accuracy", "train_fitness", "tree_size",
                             "n_features", "train_time_s"])
    ap.add_argument("--alpha", type=float, default=0.05)
    args = ap.parse_args()

    csv = os.path.join(RESULTS, "summary_runs.csv")
    if not os.path.exists(csv):
        raise SystemExit("Corre primero: python analysis/collect.py")
    df = pd.read_csv(csv)
    if args.dataset:
        df = df[df.dataset == args.dataset]
    if df.empty:
        raise SystemExit("Sin datos para ese dataset.")

    print(f"=== Resumen por estrategia ({args.dataset or 'todos'}) ===\n")
    resumen = (df.groupby("strategy")
                 .agg(n=("seed", "count"),
                      test_mean=("test_accuracy", "mean"),
                      test_std=("test_accuracy", "std"),
                      train_mean=("train_fitness", "mean"),
                      size_mean=("tree_size", "mean"),
                      feats_mean=("n_features", "mean"),
                      time_mean_s=("train_time_s", "mean"))
                 .round(2))
    resumen["acc_por_1000s"] = (resumen["test_mean"] /
                                (resumen["time_mean_s"] / 1000)).round(2)
    print(resumen.to_string())

    n_min = df.groupby("strategy").size().min()
    if n_min < 10:
        print(f"\n[!] La estrategia con menos corridas tiene n={n_min}. "
              "Con menos de ~10 semillas el test no tiene potencia: trátalo "
              "como exploratorio, no como resultado.")

    print(f"\n=== Wilcoxon rank-sum sobre '{args.metric}' (alpha={args.alpha}) ===\n")
    filas = []
    for a, b in itertools.combinations(sorted(df.strategy.unique()), 2):
        da = df[df.strategy == a].set_index("seed")[args.metric]
        db = df[df.strategy == b].set_index("seed")[args.metric]
        if len(da) >= 3 and len(db) >= 3:
            test, p, n = "rank-sum", stats.ranksums(da, db).pvalue, min(len(da), len(db))
        else:
            test, p, n = "sin datos", float("nan"), min(len(da), len(db))

        veredicto = "="
        if p == p and p < args.alpha:
            veredicto = "+" if da.mean() > db.mean() else "-"
        filas.append({"A": a, "B": b, "test": test, "n": n,
                      f"{a}_mean": round(da.mean(), 2),
                      f"{b}_mean": round(db.mean(), 2),
                      "p": round(p, 4) if p == p else None,
                      "A_vs_B": veredicto})
    print(pd.DataFrame(filas).to_string(index=False))
    print("\n'+' = A significativamente mayor que B; '-' = menor; '=' = sin diferencia.")


if __name__ == "__main__":
    main()
