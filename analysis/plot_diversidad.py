#!/usr/bin/env python3
"""
Diversidad estructural en los cuatro datasets (FEI_1, JAFFE, JAFFE_SI, KTH).

Lee el logbook de cada corrida (capítulo 'size_tree') y grafica, por
generación y promediado entre semillas:
  - fila 1: tamaño medio de la población (nodos);
  - fila 2: desviación estándar del tamaño dentro de la población, que es lo
    único guardado que aproxima la diversidad estructural.
Una columna por dataset. Cada estrategia aparece solo donde tiene corridas.

No reconstruye árboles ni evalúa nada: solo lee estadísticas (segundos).

Uso:
    python analysis/plot_diversidad.py
    python analysis/plot_diversidad.py --strategies A A_mo B C D Dw --banda
"""

import argparse
import os
import sys

import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from complexity import RESULTS, evolucion_tamano  # noqa: E402

COLORS = {"A": "#2A6CB0", "A_mo": "#1BAF7A", "A_nsga": "#EB6834", "Aw": "#7FA6D6",
          "B": "#D08A2E", "B1": "#C0392B", "C": "#6E9C4A", "C1": "#2E8B8B",
          "D": "#A0459C", "Dw": "#C98BC5", "E": "#8C6D3F", "H": "#4E5B8F"}
NOMBRE_DS = {"FEI_1": "FEI_1", "JAFFE": "JAFFE", "JAFFE_SI": "JAFFE_SI", "KTH": "KTH-TIPS"}
INK, MUTED, GRID = "#222222", "#6B6B6B", "#E3E3E3"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--strategies", nargs="+", default=["A", "A_mo", "B", "C", "D", "Dw"])
    ap.add_argument("-d", "--datasets", nargs="+", default=["FEI_1", "JAFFE", "JAFFE_SI", "KTH"])
    ap.add_argument("--banda", action="store_true",
                    help="sombrea ± 1 desviación estándar entre semillas")
    ap.add_argument("-o", "--out", default=os.path.join(RESULTS, "diversidad_estructural.png"))
    args = ap.parse_args()

    ev = evolucion_tamano(args.strategies, args.datasets)
    datasets = [d for d in args.datasets if d in set(ev.dataset)]
    presentes = [s for s in args.strategies if s in set(ev.strategy)]

    plt.rcParams.update({"font.size": 11})
    fig, axes = plt.subplots(2, len(datasets), figsize=(4.2 * len(datasets), 7.4),
                             sharex=True, squeeze=False)
    filas = [("size_avg", "Tamaño medio (nodos)"),
             ("size_std", "Desv. estándar del tamaño\n(diversidad estructural)")]

    for j, d in enumerate(datasets):
        sub = ev[ev.dataset == d]
        n_runs = sub.groupby("strategy").seed.nunique()
        for i, (col, etiqueta) in enumerate(filas):
            ax = axes[i][j]
            for s in [s for s in presentes if s in n_runs.index]:
                g = sub[sub.strategy == s].groupby("gen")[col]
                m, sd = g.mean(), g.std()
                ax.plot(m.index, m.values, color=COLORS.get(s, "#888"), linewidth=2,
                        label=s if j == 0 and i == 0 else None)
                if args.banda:
                    ax.fill_between(m.index, m - sd, m + sd, color=COLORS.get(s, "#888"),
                                    alpha=0.12, linewidth=0)
            if i == 0:
                rango = (f"{n_runs.min()}" if n_runs.min() == n_runs.max()
                         else f"{n_runs.min()}–{n_runs.max()}")
                ax.set_title(f"{NOMBRE_DS.get(d, d)}  ({rango} corridas por estrategia)",
                             fontsize=11, loc="left", color=INK)
            if j == 0:
                ax.set_ylabel(etiqueta, color=INK)
            if i == 1:
                ax.set_xlabel("Generación", color=INK)
            ax.grid(color=GRID, linewidth=0.8)
            for lado in ("top", "right"):
                ax.spines[lado].set_visible(False)
            for lado in ("left", "bottom"):
                ax.spines[lado].set_color("#BBBBBB")
            ax.tick_params(colors=MUTED)

    # La escala de la diversidad se comparte para poder comparar datasets.
    ymax = max(ax.get_ylim()[1] for ax in axes[1])
    for ax in axes[1]:
        ax.set_ylim(0, ymax)

    # Leyenda con todas las estrategias presentes en alguna columna.
    handles = [plt.Line2D([], [], color=COLORS.get(s, "#888"), linewidth=2.5, label=s)
               for s in presentes]
    fig.legend(handles=handles, loc="upper right", ncol=len(handles), frameon=False,
               bbox_to_anchor=(0.995, 1.0), fontsize=10)
    fig.suptitle("Diversidad estructural: media entre semillas", fontsize=13,
                 fontweight="bold", color=INK, x=0.01, ha="left")
    plt.tight_layout(rect=(0, 0, 1, 0.95))
    plt.savefig(args.out, dpi=200, bbox_inches="tight")
    print(f"Figura guardada en {args.out}")

    # Tabla para las cifras de la diapositiva: gen 0 -> 10 -> 50.
    ult = int(ev.gen.max())
    t = (ev[ev.gen.isin([0, 10, ult])]
         .pivot_table(index=["dataset", "strategy"], columns="gen",
                      values=["size_avg", "size_std"]).round(1))
    print("\n=== Media entre semillas, generaciones 0 / 10 / final ===")
    print(t.to_string())
    print("\n=== Desv. estándar del tamaño, promedio de todas las corridas ===")
    print(ev[ev.gen.isin([0, 10, ult])].groupby(["dataset", "gen"]).size_std.mean()
          .round(1).unstack().to_string())
    t.to_csv(os.path.join(RESULTS, "diversidad_estructural.csv"))


if __name__ == "__main__":
    main()
