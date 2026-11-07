#!/usr/bin/env python3
"""
Complejidad del árbol vs. desempeño, y evolución del tamaño durante la corrida.

  1. Spearman entre complejidad (nodos, profundidad, nº de features) y
     desempeño (test, fitness de CV) del mejor individuo de cada corrida,
     por dataset: global y dentro de cada estrategia.
  2. Dispersión nodos vs. test / fitness, un punto por corrida.
  3. Tamaño medio de la población y su dispersión por generación (capítulo
     'size_tree' del logbook), promediado entre semillas. La desviación
     estándar del tamaño es lo único guardado que aproxima la diversidad
     estructural.

Requiere: python analysis/collect.py

Uso:
    python analysis/complexity.py
    python analysis/complexity.py -d FEI_1 --strategies A B B1 C C1
"""

import argparse
import glob
import os
import pickle
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
sys.path.insert(0, os.path.join(ROOT, "src"))

COLORS = {"A": "#2A6CB0", "B": "#D08A2E", "B1": "#C0392B", "C": "#6E9C4A",
          "C1": "#2E8B8B", "D": "#A0459C",
                   "Aw": "#7FA6D6", "Dw": "#C98BC5",
                   "E": "#8C6D3F", "H": "#4E5B8F"}
COMPLEJIDAD = ["tree_size", "tree_depth", "n_features"]
DESEMPENO = ["test_accuracy", "train_fitness"]


def spearman(df, grupo):
    filas = []
    for c in COMPLEJIDAD:
        for d in DESEMPENO:
            if df[c].nunique() < 2 or df[d].nunique() < 2:
                rho, p = np.nan, np.nan
            else:
                rho, p = stats.spearmanr(df[c], df[d])
            filas.append({"grupo": grupo, "n": len(df), "complejidad": c,
                          "desempeno": d, "rho": round(rho, 2), "p": round(p, 3)})
    return filas


def evolucion_tamano(strategies, datasets):
    """Tamaño medio y std de la población por generación, una fila por
    (estrategia, dataset, semilla, gen). Lee el logbook sin reconstruir
    individuos (solo estadísticas)."""
    filas = []
    for run_dir in sorted(glob.glob(os.path.join(RESULTS, "*", "*", "seed_*"))):
        partes = run_dir.replace("\\", "/").split("/")
        strategy, dataset = partes[-3], partes[-2]
        ruta = os.path.join(run_dir, "logbook.pickle")
        if strategy not in strategies or dataset not in datasets or not os.path.exists(ruta):
            continue
        with open(ruta, "rb") as f:
            log = pickle.load(f)
        tam, fit = log.chapters["size_tree"], log.chapters["fitness"]
        filas.append(pd.DataFrame({
            "strategy": strategy, "dataset": dataset,
            "seed": int(partes[-1].replace("seed_", "")),
            "gen": tam.select("gen"), "size_avg": tam.select("avg"),
            "size_std": tam.select("std"), "fit_std": fit.select("std"),
        }))
    return pd.concat(filas, ignore_index=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--strategies", nargs="+", default=["A", "B", "B1", "C", "C1"])
    ap.add_argument("-d", "--datasets", nargs="+", default=["FEI_1", "JAFFE"])
    args = ap.parse_args()

    df = pd.read_csv(os.path.join(RESULTS, "summary_runs.csv"))
    df = df[df.strategy.isin(args.strategies) & df.dataset.isin(args.datasets)]
    datasets = [d for d in args.datasets if d in df.dataset.unique()]

    # ---- 1. Spearman --------------------------------------------------------
    filas = []
    for d in datasets:
        sub = df[df.dataset == d]
        filas += [dict(f, dataset=d) for f in spearman(sub, "todas")]
        for s in [s for s in args.strategies if s in sub.strategy.unique()]:
            filas += [dict(f, dataset=d) for f in spearman(sub[sub.strategy == s], s)]
    sp = pd.DataFrame(filas)
    sp.to_csv(os.path.join(RESULTS, "complexity_spearman.csv"), index=False)
    for d in datasets:
        print(f"\n=== {d}: Spearman complejidad vs desempeño (todas las estrategias juntas) ===")
        t = sp[(sp.dataset == d) & (sp.grupo == "todas")]
        print(t[["n", "complejidad", "desempeno", "rho", "p"]].to_string(index=False))
        print(f"--- {d}: rho de nodos vs test, dentro de cada estrategia (n=7 c/u) ---")
        t = sp[(sp.dataset == d) & (sp.grupo != "todas") & (sp.complejidad == "tree_size")
               & (sp.desempeno == "test_accuracy")]
        print(t[["grupo", "rho", "p"]].to_string(index=False))

    # ---- 2. Dispersión ------------------------------------------------------
    fig, axes = plt.subplots(len(datasets), 2, figsize=(10.5, 4.2 * len(datasets)),
                             dpi=200, squeeze=False)
    for i, d in enumerate(datasets):
        sub = df[df.dataset == d]
        for j, (col, nombre) in enumerate([("test_accuracy", "Accuracy de test (%)"),
                                           ("train_fitness", "Fitness de CV (%)")]):
            ax = axes[i][j]
            for s in [s for s in args.strategies if s in sub.strategy.unique()]:
                g = sub[sub.strategy == s]
                ax.scatter(g.tree_size, g[col], s=46, color=COLORS.get(s, "#888"),
                           edgecolor="white", linewidth=1, label=s, zorder=3)
            rho, p = stats.spearmanr(sub.tree_size, sub[col])
            ax.set_title(f"{d} · {nombre}   (Spearman ρ = {rho:+.2f}, p = {p:.2f})",
                         fontsize=10.5, loc="left")
            ax.set_xlabel("Nodos del mejor árbol")
            ax.grid(color="#e3e3e3", linewidth=0.8, zorder=0)
            for lado in ("top", "right"):
                ax.spines[lado].set_visible(False)
        axes[i][0].legend(frameon=False, fontsize=9, ncol=len(args.strategies),
                          loc="lower right")
    fig.suptitle("Complejidad vs. desempeño — un punto por corrida", fontsize=13,
                 fontweight="bold", x=0.01, ha="left")
    plt.tight_layout()
    out = os.path.join(RESULTS, "complejidad_vs_desempeno.png")
    plt.savefig(out, dpi=200, bbox_inches="tight")
    print(f"\nFigura guardada en {out}")

    # ---- 3. Evolución del tamaño -------------------------------------------
    ev = evolucion_tamano(args.strategies, datasets)
    fig, axes = plt.subplots(len(datasets), 2, figsize=(10.5, 4.0 * len(datasets)),
                             dpi=200, squeeze=False)
    for i, d in enumerate(datasets):
        sub = ev[ev.dataset == d]
        for j, (col, nombre) in enumerate([("size_avg", "Tamaño medio de la población (nodos)"),
                                           ("size_std", "Desv. estándar del tamaño (diversidad)")]):
            ax = axes[i][j]
            for s in [s for s in args.strategies if s in sub.strategy.unique()]:
                m = sub[sub.strategy == s].groupby("gen")[col].mean()
                ax.plot(m.index, m.values, color=COLORS.get(s, "#888"), linewidth=2, label=s)
            ax.set_title(f"{d} · {nombre}", fontsize=10.5, loc="left")
            ax.set_xlabel("Generación")
            ax.grid(color="#e3e3e3", linewidth=0.8)
            for lado in ("top", "right"):
                ax.spines[lado].set_visible(False)
        axes[i][0].legend(frameon=False, fontsize=9, ncol=len(args.strategies))
    fig.suptitle("Evolución del tamaño de los árboles — media entre semillas", fontsize=13,
                 fontweight="bold", x=0.01, ha="left")
    plt.tight_layout()
    out = os.path.join(RESULTS, "complejidad_evolucion.png")
    plt.savefig(out, dpi=200, bbox_inches="tight")
    print(f"Figura guardada en {out}")

    print("\n=== Tamaño medio de la población: gen 0 -> gen 10 -> final (media entre semillas) ===")
    ult = ev.groupby(["dataset", "strategy"]).gen.max().min()
    t = (ev[ev.gen.isin([0, 10, ult])]
         .pivot_table(index=["dataset", "strategy"], columns="gen",
                      values=["size_avg", "size_std"]).round(1))
    print(t.to_string())


if __name__ == "__main__":
    main()
