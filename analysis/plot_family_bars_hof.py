#!/usr/bin/env python3
"""
Diagrama de cajas (Boxplot) POR FAMILIA de operador, comparando estrategias.
Muestra la distribución entre semillas independientes (mediana, rango
intercuartílico) y superpone cada corrida como un punto, porque con ~7 corridas
por estrategia una caja sola esconde cuántos datos hay detrás.

Acepta cualquiera de los dos CSV (mismas columnas):
  - results/family_usage_by_run.csv       -> solo el mejor individuo de cada corrida
  - results/family_usage_by_run_hof.csv   -> promedio del Hall of Fame DENTRO de
                                             cada corrida (1 valor por corrida)
En ambos casos la unidad estadística es la corrida (seed), no el árbol.

Requiere: python analysis/family_usage_hof.py   (o building_blocks_freq.py)

Uso:
    python analysis/plot_family_bars_hof.py --csv results/family_usage_by_run_hof.csv
    python analysis/plot_family_bars_hof.py --strategies A B -d FEI_1
"""

import argparse
import os

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")

COLORS = {"A": "#3B6E8F", "B": "#D08A2E", "C": "#6E9C4A", "D": "#A0459C"}

# Orden fijo de familias para que el eje x sea consistente
FAMILY_ORDER = ["conv", "edge", "texture", "pool", "agg", "rescale", "root"]
FAMILY_LABELS = {
    "conv": "Convolución\n(aprendida)",
    "edge": "Bordes",
    "texture": "Textura",
    "pool": "Pooling",
    "agg": "Agregación\n(Add/Sub)",
    "rescale": "Reescalado\n(Abs/Sqrt/ReLU)",
    "root": "Concatenación",
}

KEYS = ["strategy", "dataset", "seed"]


def fill_missing_families(df, familias):
    """Los CSV solo tienen filas para familias con share > 0. Si no se rellenan,
    una corrida que NO usó una familia simplemente desaparece de esa caja y la
    mediana queda sesgada hacia arriba. Aquí se agrega share = 0 explícito,
    pero solo para las familias que aparecen al menos una vez en el CSV
    (una familia que nadie usó, como texture, no se dibuja)."""
    corridas = df[KEYS].drop_duplicates()
    grilla = corridas.merge(pd.DataFrame({"family": familias}), how="cross")
    out = grilla.merge(df[KEYS + ["family", "share"]], on=KEYS + ["family"], how="left")
    out["share"] = out["share"].fillna(0.0)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=os.path.join(RESULTS, "family_usage_by_run.csv"),
                    help="CSV de entrada (family_usage_by_run.csv o family_usage_by_run_hof.csv)")
    ap.add_argument("--strategies", nargs="+", default=["A", "B"])
    ap.add_argument("-d", "--dataset", default="FEI_1")
    ap.add_argument("-o", "--output", default=None,
                    help="PNG de salida (por defecto se deriva del CSV para no pisar el anterior)")
    args = ap.parse_args()

    if not os.path.exists(args.csv):
        raise SystemExit(f"No existe {args.csv} — corre antes: python analysis/extract_hof.py "
                         "y python analysis/family_usage_hof.py "
                         "(o python analysis/building_blocks_freq.py para el mejor individuo)")

    es_hof = "hof" in os.path.basename(args.csv)
    if args.output is None:
        sufijo = "_hof" if es_hof else ""
        args.output = os.path.join(
            RESULTS, f"familias_{'_'.join(args.strategies)}_box{sufijo}.png")

    df = pd.read_csv(args.csv)
    df = df[(df.dataset == args.dataset) & (df.strategy.isin(args.strategies))]
    if df.empty:
        raise SystemExit(f"Sin datos para {args.strategies} en {args.dataset}")

    familias = [f for f in FAMILY_ORDER if f in df.family.unique()]
    df = fill_missing_families(df, familias)
    df["share_pct"] = df["share"] * 100
    df["family_label"] = df["family"].map(FAMILY_LABELS)
    labels_orden = [FAMILY_LABELS[f] for f in familias]

    plt.rcParams.update({"font.size": 12.5})
    fig, ax = plt.subplots(figsize=(10.5, 6), dpi=200)

    common = dict(
        data=df,
        x="family_label",
        y="share_pct",
        hue="strategy",
        order=labels_orden,
        hue_order=args.strategies,
        palette=COLORS,
        ax=ax,
    )

    sns.boxplot(
        **common,
        width=0.6,
        showfliers=False,  # cada corrida se dibuja abajo como punto
        boxprops=dict(alpha=0.55),
        whiskerprops=dict(linewidth=1.2, color="#444444"),
        capprops=dict(linewidth=1.2, color="#444444"),
        medianprops=dict(color="black", linewidth=1.6),
    )

    # Guardamos los handles de las cajas antes de agregar los puntos
    handles, labels = ax.get_legend_handles_labels()

    sns.stripplot(
        **common,
        dodge=True,
        size=4.5,
        jitter=0.08,
        edgecolor="white",
        linewidth=0.6,
        alpha=0.95,
        zorder=3,
    )

    ax.set_xlabel("")
    if es_hof:
        ax.set_ylabel("% de nodos internos\n(promedio del Hall of Fame por corrida)")
        titulo = f"Uso de operadores por familia (HOF) — {args.dataset}"
    else:
        ax.set_ylabel("% de nodos internos del mejor individuo")
        titulo = f"Distribución del uso de operadores — {args.dataset}"
    ax.set_title(titulo, fontsize=13.5, fontweight="bold", pad=14)

    # Leyenda con n de corridas por estrategia (cada punto = 1 corrida)
    legend_labels = [
        f"{s} (n={df[df.strategy == s].seed.nunique()} corridas)" for s in labels
    ]
    ax.legend(handles=handles[:len(labels)], labels=legend_labels,
              loc="upper right", frameon=False, fontsize=11.5)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", linewidth=0.5, alpha=0.4, zorder=0)

    plt.tight_layout()
    plt.savefig(args.output, dpi=200, bbox_inches="tight")
    print(f"Figura guardada en {args.output}")


if __name__ == "__main__":
    main()
