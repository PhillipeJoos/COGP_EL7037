#!/usr/bin/env python3
"""
Figura de transferencia a partir de results/transfer.csv (ver transfer.py).

Un panel por dataset destino. Para cada estrategia, accuracy de test del árbol
nativo (evolucionado en ese dataset) y del transferido (evolucionado en el
otro dataset, solo se reentrena el SVM). Línea punteada: SVM sobre píxeles.
Imprime además el rank-sum nativo vs transferido por estrategia.

Uso:
    python analysis/plot_transfer.py
    python analysis/plot_transfer.py -o results/transferencia_test.png --metric cv
"""

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import ranksums

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")

COLORS = {"A": "#2A6CB0", "B": "#D08A2E", "B1": "#C0392B", "C": "#6E9C4A",
          "C1": "#2E8B7A", "D": "#7B5EA7"}
INK, MUTED, GRID = "#222222", "#6b6b6b", "#e3e3e3"
ORDEN = ["A", "B", "B1", "C", "C1", "D"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metric", choices=["test", "cv"], default="test")
    ap.add_argument("-o", "--out", default=None)
    args = ap.parse_args()

    df = pd.read_csv(os.path.join(RESULTS, "transfer.csv"))
    pix = df[df.strategy == "pixeles"].set_index("destino")[args.metric]
    arb = df[df.strategy != "pixeles"].copy()
    arb["tipo"] = np.where(arb.origen == arb.destino, "nativo", "transferido")
    estrategias = [s for s in ORDEN if s in set(arb.strategy)]
    destinos = ["FEI_1", "JAFFE"]
    otro = {"FEI_1": "JAFFE", "JAFFE": "FEI_1"}

    plt.rcParams.update({"font.size": 11})
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=False)
    rng = np.random.default_rng(0)
    etiqueta = "Accuracy de test (%)" if args.metric == "test" else "Fitness CV (%)"

    print(f"Rank-sum nativo vs transferido ({args.metric})")
    for ax, dest in zip(axes, destinos):
        for i, s in enumerate(estrategias):
            c = COLORS.get(s, "#555555")
            vals = {}
            for j, tipo in enumerate(["nativo", "transferido"]):
                v = arb[(arb.strategy == s) & (arb.destino == dest)
                        & (arb.tipo == tipo)][args.metric].to_numpy()
                vals[tipo] = v
                x = i + (j - 0.5) * 0.36
                jit = rng.uniform(-0.06, 0.06, len(v))
                if tipo == "nativo":
                    ax.scatter(x + jit, v, s=26, color=c, alpha=0.55,
                               edgecolor="white", linewidth=0.5, zorder=3)
                else:
                    ax.scatter(x + jit, v, s=26, facecolor="white", alpha=0.9,
                               edgecolor=c, linewidth=1.1, zorder=3)
                m, sd = v.mean(), v.std(ddof=1)
                ax.errorbar(x, m, yerr=sd, fmt="none", ecolor=c, elinewidth=1.4,
                            capsize=4, zorder=4)
                ax.scatter([x], [m], s=70, zorder=5, marker="D",
                           color=c if tipo == "nativo" else "white",
                           edgecolor=c, linewidth=1.6)
            p = ranksums(vals["nativo"], vals["transferido"]).pvalue
            print(f"  {dest:6s} {s:3s} nativo {vals['nativo'].mean():6.2f}  "
                  f"transferido {vals['transferido'].mean():6.2f}  p = {p:.3f}")

        if dest in pix.index:
            ax.axhline(pix[dest], color=MUTED, linestyle=(0, (4, 3)), linewidth=1, zorder=1)
            ax.text(len(estrategias) - 0.5, pix[dest], f"SVM píxeles {pix[dest]:.1f}",
                    ha="right", va="bottom", fontsize=8.5, color=MUTED)
        ax.set_xticks(range(len(estrategias)))
        ax.set_xticklabels(estrategias, color=INK)
        ax.set_xlim(-0.6, len(estrategias) - 0.4)
        ax.set_title(f"Destino {dest}  (transferido = evolucionado en {otro[dest]})",
                     fontsize=10.5, color=INK, loc="left")
        ax.set_ylabel(etiqueta, color=INK)
        ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
        for lado in ("top", "right"):
            ax.spines[lado].set_visible(False)
        for lado in ("left", "bottom"):
            ax.spines[lado].set_color("#bbbbbb")
        ax.tick_params(colors=MUTED)

    # Leyenda de forma (relleno = nativo, hueco = transferido)
    h1 = plt.Line2D([], [], marker="D", color="#555555", linestyle="none",
                    markersize=7, label="Nativo (media ± std)")
    h2 = plt.Line2D([], [], marker="D", markerfacecolor="white", color="#555555",
                    linestyle="none", markersize=7, label="Transferido (media ± std)")
    fig.legend(handles=[h1, h2], loc="upper right", frameon=False, ncol=2,
               bbox_to_anchor=(0.99, 1.0), fontsize=9.5)
    fig.suptitle("Transferencia de árboles entre datasets (7 semillas)",
                 fontsize=13, fontweight="bold", color=INK, x=0.01, ha="left")
    plt.tight_layout(rect=(0, 0, 1, 0.95))
    salida = args.out or os.path.join(RESULTS, f"transferencia_{args.metric}.png")
    plt.savefig(salida, dpi=200, bbox_inches="tight")
    print(f"Escrito {salida}")


if __name__ == "__main__":
    main()
