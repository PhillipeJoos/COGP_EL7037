#!/usr/bin/env python3
"""
Gráfico de barras horizontales: tasa de adopción de los operadores más
usados, un panel por estrategia (por defecto A y B lado a lado).

'Tasa de adopción' = en qué fracción de las corridas el operador aparece
al menos una vez en el mejor individuo (no cuánto se usa cuando aparece).
Es la métrica más fácil de explicar y defender frente a preguntas del jurado.

Requiere haber corrido antes: python analysis/building_blocks_freq.py
(lee results/operator_usage.csv)

Uso:
    python analysis/plot_ab_operators.py
    python analysis/plot_ab_operators.py --strategies A B -d FEI_1 --top 6
"""

import argparse
import os

import pandas as pd
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")

# Mismos colores por familia en todas las figuras del informe.
FAMILY_COLORS = {
    "root": "#8D6E63",
    "pool": "#C0392B",
    "conv": "#E08A2E",
    "agg": "#3B6E8F",
    "rescale": "#7E57C2",
    "edge": "#4CAF50",
    "texture": "#D96FA0",
    "otro": "#999999",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--strategies", nargs="+", default=["A", "B"])
    ap.add_argument("-d", "--dataset", default="FEI_1")
    ap.add_argument("--top", type=int, default=6, help="operadores por panel")
    ap.add_argument("-o", "--output", default=os.path.join(RESULTS, "adopcion_operadores_A_B.png"))
    args = ap.parse_args()

    csv = os.path.join(RESULTS, "operator_usage.csv")
    if not os.path.exists(csv):
        raise SystemExit("No existe results/operator_usage.csv — corre antes: python analysis/building_blocks_freq.py")

    df = pd.read_csv(csv)
    df = df[(df.dataset == args.dataset) & (df.strategy.isin(args.strategies))]
    if df.empty:
        raise SystemExit(f"Sin datos para {args.strategies} en {args.dataset}")

    n = len(args.strategies)
    fig, axes = plt.subplots(1, n, figsize=(6.2 * n, 5.5), dpi=200, sharex=True)
    if n == 1:
        axes = [axes]
    plt.rcParams.update({"font.size": 12.5})

    for ax, estrategia in zip(axes, args.strategies):
        d = (df[df.strategy == estrategia]
             .sort_values("adoption_rate", ascending=False)
             .head(args.top)
             .iloc[::-1])  # invertido para que el más alto quede arriba en barh

        colores = [FAMILY_COLORS.get(f, "#999999") for f in d.family]
        bars = ax.barh(d.operator, d.adoption_rate * 100, color=colores,
                        edgecolor="white", linewidth=0.6)
        for bar, val in zip(bars, d.adoption_rate * 100):
            ax.text(val + 2, bar.get_y() + bar.get_height() / 2,
                     f"{val:.0f}%", va="center", fontsize=11, fontweight="bold")

        ax.set_xlim(0, 115)
        n_runs = int(d.n_runs.iloc[0])
        ax.set_title(f"Estrategia {estrategia} (n={n_runs})", fontsize=13, fontweight="bold")
        ax.set_xlabel("% de corridas donde aparece")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    # leyenda de familias, compartida
    familias_presentes = sorted(df.family.unique())
    handles = [plt.Rectangle((0, 0), 1, 1, color=FAMILY_COLORS.get(f, "#999999"))
               for f in familias_presentes]
    fig.legend(handles, familias_presentes, loc="lower center", ncol=len(familias_presentes),
               frameon=False, bbox_to_anchor=(0.5, -0.05), fontsize=11)

    fig.suptitle(f"Operadores más adoptados por el mejor individuo — {args.dataset}",
                 fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(args.output, dpi=200, bbox_inches="tight")
    print(f"Figura guardada en {args.output}")


if __name__ == "__main__":
    main()
