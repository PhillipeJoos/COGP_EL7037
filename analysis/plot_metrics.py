#!/usr/bin/env python3
"""
Métricas por estrategia: una fila por dataset y una columna por métrica
(accuracy de test, fitness de train = CV de 5 folds, tamaño del árbol).

Cada punto es UNA corrida (semilla); la caja resume la distribución entre
semillas. La línea gris punteada en "accuracy de test" es la media de COGP
reportada en la Tabla V del paper (Bi et al. 2019), solo como referencia:
nuestro split de JAFFE no es el mismo que el del paper.

Debajo de cada estrategia se indica con cuántas generaciones corrió, porque
A/B (Avance 2) tienen 50 y las corridas nuevas 35 (algunas extendidas a 50).

Requiere: python analysis/collect.py   (genera results/summary_runs.csv)

Uso:
    python analysis/plot_metrics.py
    python analysis/plot_metrics.py --strategies A B B1 -d FEI_1 JAFFE
"""

import argparse
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")

# Paleta validada (CVD y separación) para A/B/B1; misma en todas las figuras.
COLORS = {"A": "#2A6CB0", "B": "#D08A2E", "B1": "#C0392B", "C": "#6E9C4A",
          "C1": "#2E8B8B", "D": "#A0459C",
                   "Aw": "#7FA6D6", "Dw": "#C98BC5",
                   "E": "#8C6D3F", "H": "#4E5B8F"}
INK, MUTED, GRID = "#222222", "#6b6b6b", "#e3e3e3"

# Tabla V de Bi et al. (2019): media de COGP en test.
PAPER_COGP = {"FEI_1": 94.60, "JAFFE": 86.41, "KTH": 78.49}

METRICAS = [
    ("test_accuracy", "Accuracy de test (%)"),
    ("train_fitness", "Fitness de train, CV 5 folds (%)"),
    ("tree_size", "Tamaño del mejor árbol (nodos)"),
]


def generaciones_por_corrida(df):
    """Lee 'generations' de cada metrics.json (summary_runs.csv no la trae)."""
    gens = []
    for p in df["path"]:
        with open(os.path.join(p, "metrics.json"), encoding="utf-8") as f:
            gens.append(json.load(f).get("generations"))
    return gens


def etiqueta_gen(gens):
    vals = sorted(set(int(g) for g in gens if g is not None))
    if len(vals) == 1:
        return f"{vals[0]} gen"
    n50 = sum(1 for g in gens if g == max(vals))
    return f"{min(vals)} gen ({n50} a {max(vals)})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--strategies", nargs="+", default=["A", "B", "B1"])
    ap.add_argument("-d", "--datasets", nargs="+", default=["FEI_1", "JAFFE"])
    ap.add_argument("-o", "--output", default=None)
    args = ap.parse_args()

    csv = os.path.join(RESULTS, "summary_runs.csv")
    if not os.path.exists(csv):
        raise SystemExit("Corre primero: python analysis/collect.py")
    df = pd.read_csv(csv)
    df = df[df.strategy.isin(args.strategies) & df.dataset.isin(args.datasets)].copy()
    if df.empty:
        raise SystemExit("Sin corridas para esas estrategias/datasets.")
    df["generations"] = generaciones_por_corrida(df)

    datasets = [d for d in args.datasets if d in df.dataset.unique()]
    fig, axes = plt.subplots(len(datasets), len(METRICAS),
                             figsize=(4.6 * len(METRICAS), 4.2 * len(datasets)),
                             dpi=200, squeeze=False)
    plt.rcParams.update({"font.size": 11})
    rng = np.random.default_rng(0)            # jitter reproducible

    for i, dataset in enumerate(datasets):
        sub = df[df.dataset == dataset]
        estrategias = [s for s in args.strategies if s in sub.strategy.unique()]
        for j, (col, titulo) in enumerate(METRICAS):
            ax = axes[i][j]
            for k, s in enumerate(estrategias):
                vals = sub[sub.strategy == s][col].to_numpy()
                c = COLORS.get(s, "#888888")
                ax.boxplot(vals, positions=[k], widths=0.5, showfliers=False,
                           patch_artist=True,
                           boxprops=dict(facecolor=c + "33", edgecolor=c, linewidth=1.2),
                           medianprops=dict(color=c, linewidth=2),
                           whiskerprops=dict(color=c, linewidth=1),
                           capprops=dict(color=c, linewidth=1))
                x = k + rng.uniform(-0.12, 0.12, size=len(vals))
                ax.scatter(x, vals, s=34, color=c, edgecolor="white",
                           linewidth=1.2, zorder=3)

            if col == "test_accuracy" and dataset in PAPER_COGP:
                y = PAPER_COGP[dataset]
                ax.axhline(y, color=MUTED, linestyle=(0, (4, 3)), linewidth=1, zorder=1)
                ax.text(-0.55, y, f"COGP paper {y:.2f}", ha="left", va="bottom",
                        fontsize=8.5, color=MUTED, zorder=2.5,
                        bbox=dict(facecolor="white", edgecolor="none", pad=1))

            gen_lbl = [etiqueta_gen(sub[sub.strategy == s]["generations"]) for s in estrategias]
            ax.set_xticks(range(len(estrategias)))
            ns = [int((sub.strategy == s).sum()) for s in estrategias]
            # Si todas tienen las mismas generaciones, la línea "50 gen" sobra y con
            # muchas estrategias las etiquetas se pisan: se omite (va en el título).
            una_gen = len(set(gen_lbl)) == 1
            etiquetas = [f"{s}\nn={n}" if una_gen else f"{s}\n{g}\nn={n}"
                         for s, g, n in zip(estrategias, gen_lbl, ns)]
            ax.set_xticklabels(etiquetas, color=INK, fontsize=9.5 if len(estrategias) <= 8 else 8.5)
            ax.set_xlim(-0.6, len(estrategias) - 0.4)
            ax.set_title(f"{dataset} · {titulo}", fontsize=10.5, color=INK, loc="left")
            ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
            for lado in ("top", "right"):
                ax.spines[lado].set_visible(False)
            for lado in ("left", "bottom"):
                ax.spines[lado].set_color("#bbbbbb")
            ax.tick_params(colors=MUTED)

    gens = sorted(set(int(g) for g in df["generations"].dropna()))
    extra = f" · {gens[0]} generaciones" if len(gens) == 1 else ""
    fig.suptitle(f"Métricas por estrategia — cada punto es una semilla{extra}",
                 fontsize=13, fontweight="bold", color=INK, x=0.01, ha="left")
    plt.tight_layout()
    salida = args.output or os.path.join(
        RESULTS, f"metricas_{'_'.join(args.strategies)}.png")
    plt.savefig(salida, dpi=200, bbox_inches="tight")
    print(f"Figura guardada en {salida}")

    # Tabla resumen en consola (media ± std por estrategia y dataset)
    tabla = (df.groupby(["dataset", "strategy"])[[m for m, _ in METRICAS]]
               .agg(["mean", "std"]).round(2))
    print("\n", tabla.to_string())


if __name__ == "__main__":
    main()
