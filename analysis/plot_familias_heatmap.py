#!/usr/bin/env python3
"""
Heatmap del uso de familias de operadores (Hall of Fame) por estrategia,
FEI_1 y JAFFE lado a lado. Reemplaza los boxplots de la diapo "¿Qué
operadores emergen?".

Cada celda es la media entre corridas del % de nodos internos que cae en la
familia (primero se promedia dentro de cada corrida sobre su HOF, ver
family_usage_hof.py). Las familias que la estrategia no tiene disponibles se
marcan "n/d" en gris, en vez de un 0 que se confunde con "no se usó".

Uso:
    python analysis/plot_familias_heatmap.py
    python analysis/plot_familias_heatmap.py --datasets JAFFE JAFFE_SI \
        --estrategias A B C D --alto 4.2 -o results/familias_heatmap_hof_JAFFE_SI.png
"""

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")

ESTRATEGIAS = ["A", "B", "B1", "C", "C1", "D", "E", "H"]
FAMILIAS = ["conv", "edge", "texture", "pool", "agg", "rescale", "root"]
ETIQUETAS = {
    "conv": "Convolución\n(aprendida)",
    "edge": "Bordes",
    "texture": "Textura",
    "pool": "Pooling",
    "agg": "Agregación\n(Add/Sub)",
    "rescale": "Reescalado\n(Abs, Sqrt,\nReLU)",
    "root": "Concat.\n(raíz)",
}
# Familias que cada estrategia tiene en su conjunto de funciones (src/strategies.py).
BASE = {"conv", "pool", "agg", "rescale", "root"}
DISPONIBLE = {
    "A": BASE,
    "B": BASE | {"edge"},
    "B1": BASE | {"edge"},
    "C": BASE | {"texture"},
    "C1": BASE | {"texture"},
    "D": {"conv", "pool", "root"},
    "Aw": BASE,
    "Dw": {"conv", "pool", "root"},
    "E": BASE | {"edge", "texture"},
    "H": BASE | {"edge", "texture"},
}
ETIQ_ESTRATEGIA = {
    "A": "A · original",
    "B": "B · bordes",
    "B1": "B1 · bordes 1ª capa",
    "C": "C · textura",
    "C1": "C1 · textura 1ª capa",
    "D": "D · restringida",
    "Aw": "Aw · original, pesos v2",
    "Dw": "Dw · restringida, pesos v2",
    "E": "E · bordes + textura",
    "H": "H · jerarquía",
}

TITULOS = {"JAFFE_SI": "JAFFE_SI (personas nuevas)"}

AZUL = "#2B5DDF"  # azul de los títulos de la presentación
TINTA = "#1F2433"
GRIS_ND = "#E6E7EB"


def etiqueta_n(n_corr, estrategia, datasets):
    ns = [int(n_corr.get((d, estrategia), 0)) for d in datasets]
    return str(ns[0]) if len(set(ns)) == 1 else "/".join(map(str, ns))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=os.path.join(RESULTS, "family_usage_by_run_hof.csv"))
    ap.add_argument("-o", "--output", default=os.path.join(RESULTS, "familias_heatmap_hof.png"))
    ap.add_argument("--vmax", type=float, default=40.0,
                    help="tope de la escala de color; D (~66%% conv) satura pero muestra su número")
    ap.add_argument("--datasets", nargs="+", default=["FEI_1", "JAFFE"])
    ap.add_argument("--estrategias", nargs="+", default=ESTRATEGIAS)
    ap.add_argument("--alto", type=float, default=6.2, help="alto de la figura en pulgadas")
    ap.add_argument("--nota", default="% de nodos internos (promedio del Hall of Fame de cada corrida), "
                    "media ± desv. estándar entre corridas · n = corridas por estrategia · "
                    "n/d = familia no disponible")
    args = ap.parse_args()
    estrategias = args.estrategias

    df = pd.read_csv(args.csv)
    ancho = df.pivot_table(index=["strategy", "dataset", "seed"], columns="family",
                           values="share", fill_value=0.0).reset_index()
    medias = ancho.groupby(["dataset", "strategy"])[FAMILIAS].mean() * 100
    desv = ancho.groupby(["dataset", "strategy"])[FAMILIAS].std(ddof=1) * 100  # entre corridas
    n_corr = ancho.groupby(["dataset", "strategy"]).size()

    cmap = LinearSegmentedColormap.from_list("azul", ["#F4F7FE", "#A9BEF2", AZUL, "#132E7A"])

    plt.rcParams.update({"font.family": "Arial", "font.size": 13})
    fig, axes = plt.subplots(1, len(args.datasets), figsize=(18.8, args.alto), sharey=True)
    axes = np.atleast_1d(axes)
    fig.patch.set_facecolor("white")

    for ax, dataset in zip(axes, args.datasets):
        ax.set_facecolor("white")
        for i, est in enumerate(estrategias):
            for j, fam in enumerate(FAMILIAS):
                if fam not in DISPONIBLE[est]:
                    ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, facecolor=GRIS_ND,
                                               edgecolor="white", linewidth=2.5))
                    ax.text(j, i, "n/d", ha="center", va="center", fontsize=13, color="#9A9DA6")
                    continue
                v = medias.loc[(dataset, est), fam]
                t = min(v / args.vmax, 1.0)
                ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, facecolor=cmap(t),
                                           edgecolor="white", linewidth=2.5))
                color = "white" if t > 0.55 else TINTA
                ax.text(j, i - 0.12, f"{v:.0f}", ha="center", va="center", fontsize=17,
                        fontweight="bold" if fam in ("edge", "texture") else "normal",
                        color=color)
                ax.text(j, i + 0.26, f"± {desv.loc[(dataset, est), fam]:.0f}", ha="center",
                        va="center", fontsize=13, color=color, alpha=0.85)

        ax.set_xlim(-0.5, len(FAMILIAS) - 0.5)
        ax.set_ylim(len(estrategias) - 0.5, -0.5)
        ax.set_xticks(range(len(FAMILIAS)))
        ax.set_xticklabels([ETIQUETAS[f] for f in FAMILIAS], fontsize=13.5, color=TINTA)
        ax.xaxis.tick_top()
        ax.set_yticks(range(len(estrategias)))
        ax.set_yticklabels(
            # n real de corridas; el eje y es compartido, así que si difiere entre
            # paneles se muestran todos ("5/3" = 5 en el primer panel, 3 en el segundo).
            [f"{ETIQ_ESTRATEGIA[e]}  (n={etiqueta_n(n_corr, e, args.datasets)})"
             for e in estrategias], fontsize=15, color=TINTA)
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(TITULOS.get(dataset, dataset), fontsize=19, fontweight="bold", color=AZUL, pad=52, loc="left")

    fig.text(0.995, 0.01, args.nota,
             ha="right", va="bottom", fontsize=13, color="#6B6F7B")
    fig.tight_layout(rect=(0, 0.2 / args.alto, 1, 1), w_pad=2.5)
    fig.savefig(args.output, dpi=200, facecolor="white")
    print("Guardado:", args.output)


if __name__ == "__main__":
    main()
