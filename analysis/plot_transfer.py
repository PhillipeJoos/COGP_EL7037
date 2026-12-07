#!/usr/bin/env python3
"""
Figuras de transferencia a partir de results/transfer.csv (ver transfer.py).

1) transferencia_matriz.png — matriz origen x destino. Cada celda es la
   accuracy de test media de los árboles evolucionados en ORIGEN y usados en
   DESTINO (solo se reentrena el SVM), promediando las estrategias de
   --mapa (por defecto A, B y C, las únicas que existen en los 4 datasets).
   La diagonal es el árbol nativo. Entre paréntesis, la diferencia con el
   nativo del destino en puntos porcentuales; el color es esa diferencia.
   Las celdas JAFFE <-> JAFFE_SI quedan en gris (comparten imágenes).

2) transferencia_detalle.png — un panel por destino, una columna por
   estrategia: nativo (rombo relleno) y cada origen (marcador hueco), media
   ± std entre semillas. Línea punteada: SVM sobre píxeles.

Imprime el rank-sum transferido vs nativo por (destino, estrategia, origen).

Uso:
    python analysis/plot_transfer.py
    python analysis/plot_transfer.py --mapa A B C D --metric cv
"""

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm
from scipy.stats import ranksums

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")

COLORS = {"A": "#2A6CB0", "B": "#D08A2E", "B1": "#C0392B", "C": "#6E9C4A",
          "C1": "#2E8B7A", "D": "#7B5EA7", "Dw": "#C98BC5"}
ORDEN_S = ["A", "B", "B1", "C", "C1", "D", "Dw"]
ORDEN_D = ["FEI_1", "JAFFE", "JAFFE_SI", "KTH"]
NOMBRE = {"FEI_1": "FEI_1", "JAFFE": "JAFFE", "JAFFE_SI": "JAFFE_SI", "KTH": "KTH-TIPS"}
MARCA = {"FEI_1": "o", "JAFFE": "s", "JAFFE_SI": "^", "KTH": "v"}
FUGA = {frozenset({"JAFFE", "JAFFE_SI"})}
INK, MUTED, GRID = "#222222", "#6b6b6b", "#e3e3e3"


def estilo(ax):
    ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
    for lado in ("top", "right"):
        ax.spines[lado].set_visible(False)
    for lado in ("left", "bottom"):
        ax.spines[lado].set_color("#bbbbbb")
    ax.tick_params(colors=MUTED)


def matriz(arb, pix, dsets, estrategias, metric, salida):
    # Media por estrategia primero y luego entre estrategias, para que una
    # estrategia con más semillas no pese más.
    por_s = arb[arb.strategy.isin(estrategias)].groupby(
        ["origen", "destino", "strategy"])[metric].mean()
    media = por_s.groupby(["origen", "destino"]).mean()
    nativo = {d: media.get((d, d), np.nan) for d in dsets}

    n = len(dsets)
    val = np.full((n, n), np.nan)
    delta = np.full((n, n), np.nan)
    for i, o in enumerate(dsets):
        for j, d in enumerate(dsets):
            if (o, d) in media.index:
                val[i, j] = media[(o, d)]
                delta[i, j] = 0.0 if o == d else media[(o, d)] - nativo[d]

    lim = np.nanmax(np.abs(delta)) if np.isfinite(delta).any() else 1.0
    fig, ax = plt.subplots(figsize=(1.9 * n + 2.2, 1.6 * n + 1.6))
    im = ax.imshow(np.where(np.eye(n, dtype=bool), np.nan, delta), cmap="RdBu",
                   norm=TwoSlopeNorm(vcenter=0, vmin=-lim, vmax=max(lim, 1e-6)))
    for i, o in enumerate(dsets):
        for j, d in enumerate(dsets):
            if frozenset({o, d}) in FUGA and o != d:
                ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, color="#DDDDDD"))
                ax.text(j, i, "comparten\nimágenes", ha="center", va="center",
                        fontsize=8.5, color=MUTED)
            elif o == d:
                ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, color="#F4F4F4"))
                ax.text(j, i, f"{val[i, j]:.1f}\nnativo", ha="center", va="center",
                        fontsize=10, fontweight="bold", color=INK)
            elif np.isfinite(val[i, j]):
                oscuro = abs(delta[i, j]) > 0.6 * lim
                ax.text(j, i, f"{val[i, j]:.1f}\n({delta[i, j]:+.1f})", ha="center",
                        va="center", fontsize=10, color="white" if oscuro else INK)
    ax.set_xticks(range(n))
    ax.set_xticklabels([f"{NOMBRE[d]}\npíxeles {pix[d]:.1f}" if d in pix.index else NOMBRE[d]
                        for d in dsets], fontsize=9.5)
    ax.set_yticks(range(n))
    ax.set_yticklabels([NOMBRE[d] for d in dsets], fontsize=9.5)
    ax.set_xlabel("Destino (se reentrena solo el SVM)", color=INK)
    ax.set_ylabel("Origen (donde evolucionó el árbol)", color=INK)
    ax.tick_params(length=0)
    for lado in ax.spines.values():
        lado.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03)
    cb.set_label("Diferencia con el nativo (pp)", color=INK)
    etiqueta = "test" if metric == "test" else "fitness de CV"
    ax.set_title(f"Transferencia de árboles: accuracy de {etiqueta} (%), "
                 f"media de {', '.join(estrategias)}", fontsize=11.5, loc="left",
                 color=INK, pad=12)
    plt.tight_layout()
    plt.savefig(salida, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Escrito {salida}")


def detalle(arb, pix, dsets, metric, salida):
    filas_fig = int(np.ceil(len(dsets) / 2))
    fig, axes = plt.subplots(filas_fig, 2, figsize=(14, 4.6 * filas_fig), squeeze=False)
    etiqueta = "Accuracy de test (%)" if metric == "test" else "Fitness CV (%)"
    for ax, dest in zip(axes.flat, dsets):
        sub = arb[arb.destino == dest]
        estrategias = [s for s in ORDEN_S if s in set(sub.strategy)]
        origenes = [o for o in dsets if o in set(sub.origen)]
        ancho = 0.8 / max(len(origenes), 1)
        for i, s in enumerate(estrategias):
            c = COLORS.get(s, "#555555")
            for k, o in enumerate(origenes):
                v = sub[(sub.strategy == s) & (sub.origen == o)][metric].dropna().to_numpy()
                if len(v) == 0:
                    continue
                x = i - 0.4 + ancho * (k + 0.5)
                nativo = o == dest
                ax.errorbar(x, v.mean(), yerr=v.std(ddof=1) if len(v) > 1 else 0,
                            fmt="none", ecolor=c, elinewidth=1.3, capsize=3, zorder=3)
                ax.scatter([x], [v.mean()], s=70 if nativo else 48, zorder=4,
                           marker="D" if nativo else MARCA[o],
                           color=c if nativo else "white", edgecolor=c, linewidth=1.5)
        if dest in pix.index:
            ax.axhline(pix[dest], color=MUTED, linestyle=(0, (4, 3)), linewidth=1, zorder=1)
            ax.text(len(estrategias) - 0.45, pix[dest], f"SVM píxeles {pix[dest]:.1f}",
                    ha="right", va="bottom", fontsize=8.5, color=MUTED)
        ax.set_xticks(range(len(estrategias)))
        ax.set_xticklabels(estrategias, color=INK)
        ax.set_xlim(-0.6, len(estrategias) - 0.4)
        ax.set_title(f"Destino {NOMBRE[dest]}", fontsize=11, color=INK, loc="left")
        ax.set_ylabel(etiqueta, color=INK)
        estilo(ax)
    for ax in list(axes.flat)[len(dsets):]:
        ax.set_visible(False)

    handles = [plt.Line2D([], [], marker="D", color="#555555", linestyle="none",
                          markersize=7, label="Nativo")]
    handles += [plt.Line2D([], [], marker=MARCA[o], markerfacecolor="white", color="#555555",
                           linestyle="none", markersize=7, label=f"Desde {NOMBRE[o]}")
                for o in dsets]
    fig.legend(handles=handles, loc="upper right", frameon=False, ncol=len(handles),
               bbox_to_anchor=(0.995, 1.0), fontsize=9.5)
    fig.suptitle("Transferencia de árboles entre datasets (media ± std entre semillas)",
                 fontsize=13, fontweight="bold", color=INK, x=0.01, ha="left")
    plt.tight_layout(rect=(0, 0, 1, 0.95))
    plt.savefig(salida, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Escrito {salida}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metric", choices=["test", "cv"], default="test")
    ap.add_argument("--mapa", nargs="+", default=["A", "B", "C"],
                    help="estrategias que se promedian en la matriz")
    args = ap.parse_args()

    df = pd.read_csv(os.path.join(RESULTS, "transfer.csv"))
    pix = df[df.strategy == "pixeles"].set_index("destino")[args.metric]
    arb = df[(df.strategy != "pixeles") & df[args.metric].notna()].copy()
    dsets = [d for d in ORDEN_D if d in set(arb.destino) | set(arb.origen)]

    plt.rcParams.update({"font.size": 11})
    matriz(arb, pix, dsets, args.mapa, args.metric,
           os.path.join(RESULTS, f"transferencia_matriz_{args.metric}.png"))
    detalle(arb, pix, dsets, args.metric,
            os.path.join(RESULTS, f"transferencia_detalle_{args.metric}.png"))

    print(f"\nRank-sum transferido vs nativo ({args.metric}), sin corregir")
    for dest in dsets:
        for s in [s for s in ORDEN_S if s in set(arb.strategy)]:
            nat = arb[(arb.destino == dest) & (arb.origen == dest) & (arb.strategy == s)][args.metric]
            if len(nat) < 2:
                continue
            for o in [o for o in dsets if o != dest]:
                tr = arb[(arb.destino == dest) & (arb.origen == o) & (arb.strategy == s)][args.metric]
                if len(tr) < 2:
                    continue
                p = ranksums(nat, tr).pvalue
                print(f"  {dest:8s} {s:3s} desde {o:8s} nativo {nat.mean():6.2f}  "
                      f"transferido {tr.mean():6.2f}  Δ {tr.mean() - nat.mean():+6.2f}  p = {p:.3f}")


if __name__ == "__main__":
    main()
