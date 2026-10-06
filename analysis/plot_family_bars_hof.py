#!/usr/bin/env python3
"""
Diagrama de cajas (Boxplot) POR FAMILIA de operador. Por defecto compara
ESTRATEGIAS dentro de un mismo dataset (A vs B en FEI_1, por ejemplo).
Con --compare datasets compara al reves: fija UNA estrategia y compara
DATASETS entre si (util cuando a una estrategia le falta correr en algun
dataset todavia, como A en JAFFE mientras B sigue corriendo).

Muestra la distribución entre semillas independientes (mediana, rango
intercuartílico) por cada combinacion (estrategia, dataset, family).

Acepta cualquiera de los dos CSV (mismas columnas):
  - results/family_usage_by_run.csv       -> solo el mejor individuo de cada corrida
  - results/family_usage_by_run_hof.csv   -> promedio del Hall of Fame DENTRO de
                                             cada corrida (1 valor por corrida)
En ambos casos la unidad estadística es la corrida (seed), no el árbol.

Requiere: python analysis/family_usage_hof.py   (o building_blocks_freq.py)

Uso:
    # comparar estrategias dentro de un dataset (default)
    python analysis/plot_family_bars_hof.py --csv results/family_usage_by_run_hof.csv -d FEI_1
    python analysis/plot_family_bars_hof.py --strategies A B -d JAFFE

    # comparar datasets para UNA estrategia (ej: todavia no hay B en JAFFE)
    python analysis/plot_family_bars_hof.py --compare datasets --strategies A -d FEI_1 JAFFE \\
        --csv results/family_usage_by_run_hof.csv
"""

import argparse
import os

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")

<<<<<<< HEAD
COLORS_STRATEGY = {"A": "#2A6CB0", "B": "#D08A2E", "B1": "#C0392B", "C": "#6E9C4A", "D": "#A0459C"}
COLORS_DATASET = {"FEI_1": "#3B6E8F", "JAFFE": "#D08A2E"}
=======
COLORS_STRATEGY = {"A": "#3B6E8F", "B": "#D08A2E", "B1": "#C0392B", "C": "#6E9C4A",
                   "C1": "#2E8B8B", "D": "#A0459C"}
COLORS_DATASET = {"FEI_1": "#3B6E8F", "JAFFE": "#D08A2E", "JAFFE_SI": "#7E57C2"}
>>>>>>> e7c46ad2c1b77be37e82aebeb704ed05ccde681f
COLOR_DEFECTO = "#999999"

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
    ap.add_argument("--strategies", nargs="+", default=["A", "B"],
                    help="con --compare strategies (default): las 2+ que se comparan. "
                         "con --compare datasets: la (1 sola) que se fija.")
    ap.add_argument("-d", "--datasets", nargs="+", required=True,
                    help="con --compare strategies (default): el (1 solo) dataset a graficar. "
                         "con --compare datasets: los 2+ que se comparan.")
    ap.add_argument("--compare", choices=["strategies", "datasets"], default="strategies",
                    help="que variable va en la leyenda/colores: 'strategies' (default) compara "
                         "estrategias dentro de un dataset; 'datasets' compara el mismo "
                         "individuo/HOF de UNA estrategia entre datasets, por ejemplo A en FEI_1 "
                         "contra A en JAFFE.")
    ap.add_argument("-o", "--output", default=None,
                    help="PNG de salida (por defecto se deriva del CSV, las estrategias y el/los "
                         "dataset(s) para no pisar el de otra combinación)")
    args = ap.parse_args()

    if args.compare == "strategies":
        hue_col, hue_values = "strategy", args.strategies
        fijo_col, fijo_values = "dataset", args.datasets
    else:
        hue_col, hue_values = "dataset", args.datasets
        fijo_col, fijo_values = "strategy", args.strategies

    if len(hue_values) < 2:
        arg_hue = "--strategies" if args.compare == "strategies" else "-d/--datasets"
        raise SystemExit(f"--compare {args.compare} necesita 2 o más valores en {arg_hue} "
                         "para poder comparar algo.")
    if len(fijo_values) != 1:
        arg_fijo = "-d/--datasets" if args.compare == "strategies" else "--strategies"
        raise SystemExit(f"--compare {args.compare} necesita exactamente 1 valor en {arg_fijo} "
                         "(el que se mantiene fijo).")
    fijo_value = fijo_values[0]

    if not os.path.exists(args.csv):
        raise SystemExit(f"No existe {args.csv} — corre antes: python analysis/extract_hof.py "
                         "y python analysis/family_usage_hof.py "
                         "(o python analysis/building_blocks_freq.py para el mejor individuo)")

    es_hof = "hof" in os.path.basename(args.csv)
    if args.output is None:
        sufijo = "_hof" if es_hof else ""
        if args.compare == "strategies":
            args.output = os.path.join(
                RESULTS, f"familias_{'_'.join(hue_values)}_{fijo_value}_box{sufijo}.png")
        else:
            args.output = os.path.join(
                RESULTS, f"familias_{fijo_value}_{'_'.join(hue_values)}_box{sufijo}.png")

    df = pd.read_csv(args.csv)
    df = df[df.strategy.isin(args.strategies) & df.dataset.isin(args.datasets)]
    if df.empty:
        raise SystemExit(f"Sin datos para estrategias={args.strategies} datasets={args.datasets}")

    familias = [f for f in FAMILY_ORDER if f in df.family.unique()]
    df = fill_missing_families(df, familias)
    df["share_pct"] = df["share"] * 100
    df["family_label"] = df["family"].map(FAMILY_LABELS)
    labels_orden = [FAMILY_LABELS[f] for f in familias]

    paleta_base = COLORS_STRATEGY if hue_col == "strategy" else COLORS_DATASET
    palette = {v: paleta_base.get(v, COLOR_DEFECTO) for v in hue_values}

    plt.rcParams.update({"font.size": 12.5})
    fig, ax = plt.subplots(figsize=(10.5, 6), dpi=200)

    common = dict(
        data=df,
        x="family_label",
        y="share_pct",
        hue=hue_col,
        order=labels_orden,
        hue_order=hue_values,
        palette=palette,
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

    ax.set_xlabel("")
    etiqueta_fijo = f"Estrategia {fijo_value}" if args.compare == "datasets" else fijo_value
    if es_hof:
        ax.set_ylabel("% de nodos internos\n(promedio del Hall of Fame por corrida)")
        titulo = f"Distribución del uso de operadores (HOF) — {etiqueta_fijo}"
    else:
        ax.set_ylabel("% de nodos internos del mejor individuo")
        titulo = f"Distribución del uso de operadores (Mejor individuo) — {etiqueta_fijo}"
    ax.set_title(titulo, fontsize=13.5, fontweight="bold", pad=14)

    # Leyenda con n de corridas por grupo (cada punto = 1 corrida)
    legend_labels = [
        f"{v} (n={df[df[hue_col] == v].seed.nunique()} corridas)" for v in labels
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
