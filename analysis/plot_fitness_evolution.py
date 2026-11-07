#!/usr/bin/env python3
"""
Curva de convergencia: fitness (CV sobre train, el mismo que train_fitness
en metrics.json) por generacion, promediada entre semillas de una misma
(estrategia, dataset), con desviacion estandar ENTRE SEMILLAS sombreada
alrededor. Un panel por dataset, una linea por estrategia -- pensado para
decidir si GENERATIONS (default 50, env COGP_GENERATIONS en experiment.py)
es necesario o si la curva ya aplano antes.

Usa logbook.pickle (lo guarda experiment.py en cada corrida), no
metrics.json ni hof.pickle -- ahi solo queda el resumen final de la
corrida, el logbook tiene la serie completa generacion a generacion. A
diferencia de hof.pickle, el logbook NO necesita reconstruir el
pset/creator del proyecto para deserializar: solo contiene objetos
estandar de deap.tools (Logbook/Statistics/MultiStatistics), no
Individual con Ephemeral dinamicos -- por eso este script no importa
gp_tree/strategies/primitives como branch_importance.py.

Grafica una de dos metricas del chapter "fitness" del MultiStatistics que
registra experiment.py (avg/std/min/max sobre TODA la poblacion de esa
generacion):
  --metric max (default): fitness del mejor individuo de la generacion.
    Es la curva relevante para decidir cuantas generaciones hacen falta --
    si deja de subir, generaciones extra son costo (tiempo de entrenamiento)
    sin beneficio (mejor individuo final).
  --metric avg: fitness promedio de TODA la poblacion en esa generacion.
    Baja si hay mucha diversidad / muchos individuos malos todavia en la
    poblacion; util para ver que tan rapido converge la poblacion completa,
    no solo el mejor individuo.

Uso:
    python analysis/plot_fitness_evolution.py
    python analysis/plot_fitness_evolution.py --strategies A B -d FEI_1 JAFFE
    python analysis/plot_fitness_evolution.py --metric avg -d JAFFE
"""

import argparse
import glob
import os
import pickle

import matplotlib.pyplot as plt
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")

# Mismos colores por estrategia que plot_family_bars_hof.py, para que las
# figuras del informe sean consistentes entre si.
COLORS = {"A": "#2A6CB0", "B": "#D08A2E", "B1": "#C0392B", "C": "#6E9C4A",
          "C1": "#2E8B8B", "D": "#A0459C",
                   "Aw": "#7FA6D6", "Dw": "#C98BC5",
                   "E": "#8C6D3F", "H": "#4E5B8F"}


def cargar_logbook(run_dir):
    ruta = os.path.join(run_dir, "logbook.pickle")
    if not os.path.exists(ruta):
        return None
    with open(ruta, "rb") as f:
        log = pickle.load(f)
    fit_log = log.chapters["fitness"]
    return pd.DataFrame({
        "gen": fit_log.select("gen"),
        "avg": fit_log.select("avg"),
        "max": fit_log.select("max"),
    })


def recolectar(strategies, datasets):
    filas = []
    for run_dir in sorted(glob.glob(os.path.join(RESULTS, "*", "*", "seed_*"))):
        partes = run_dir.replace("\\", "/").split("/")
        seed = int(partes[-1].replace("seed_", ""))
        dataset, strategy = partes[-2], partes[-3]
        if strategy not in strategies or dataset not in datasets:
            continue
        df = cargar_logbook(run_dir)
        if df is None:
            print(f"  [saltado] no existe logbook.pickle en {run_dir}")
            continue
        df["strategy"] = strategy
        df["dataset"] = dataset
        df["seed"] = seed
        filas.append(df)
    if not filas:
        raise SystemExit(
            "No encontre ningun logbook.pickle para esa combinacion de "
            "estrategias/datasets -- revisa que las corridas ya hayan terminado."
        )
    return pd.concat(filas, ignore_index=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--strategies", nargs="+", default=["A", "B"])
    ap.add_argument("-d", "--datasets", nargs="+", default=["FEI_1", "JAFFE"])
    ap.add_argument("--metric", choices=["avg", "max"], default="max",
                     help="max = fitness del mejor individuo por generacion (default); "
                          "avg = fitness promedio de toda la poblacion")
    ap.add_argument("-o", "--output", default=None,
                     help="PNG de salida (por defecto se deriva de las estrategias y la metrica)")
    args = ap.parse_args()

    df = recolectar(args.strategies, args.datasets)

    if args.output is None:
        args.output = os.path.join(
            RESULTS, f"fitness_evolucion_{'_'.join(args.strategies)}_{args.metric}.png")

    datasets_presentes = [d for d in args.datasets if d in df.dataset.unique()]
    n = len(datasets_presentes)
    fig, axes = plt.subplots(1, n, figsize=(6.5 * n, 5), dpi=200)
    if n == 1:
        axes = [axes]
    plt.rcParams.update({"font.size": 12})

    for ax, dataset in zip(axes, datasets_presentes):
        sub = df[df.dataset == dataset]
        for estrategia in args.strategies:
            s = sub[sub.strategy == estrategia]
            if s.empty:
                continue
            # Promedio y desviacion ENTRE SEMILLAS en cada generacion (no
            # confundir con avg/std que ya trae el logbook, que es DENTRO
            # de la poblacion de una sola corrida).
            resumen = s.groupby("gen")[args.metric].agg(["mean", "std", "count"]).reset_index()
            n_seeds = int(resumen["count"].max())
            n_seeds_min = int(resumen["count"].min())
            color = COLORS.get(estrategia, "#999999")
            etiqueta = f"{estrategia} (n={n_seeds} seeds)"
            if n_seeds_min < n_seeds:
                etiqueta = f"{estrategia} (n={n_seeds}, cae a {n_seeds_min} en las ultimas gens)"
            ax.plot(resumen["gen"], resumen["mean"], color=color, linewidth=1.8, label=etiqueta)
            ax.fill_between(resumen["gen"],
                             resumen["mean"] - resumen["std"],
                             resumen["mean"] + resumen["std"],
                             color=color, alpha=0.2, linewidth=0)
        ax.set_title(dataset, fontsize=13, fontweight="bold")
        ax.set_xlabel("generación")
        ax.set_ylabel(f"fitness ({args.metric}, train CV, %)")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="y", linestyle="--", linewidth=0.5, alpha=0.4, zorder=0)
        ax.legend(frameon=False, loc="lower right", fontsize=10.5)

    etiqueta_metrica = "mejor individuo" if args.metric == "max" else "promedio de la población"
    fig.suptitle(f"Convergencia del fitness por generación ({etiqueta_metrica}) "
                 f"— media entre semillas, sombra = desv. estándar",
                 fontsize=13.5, fontweight="bold")
    plt.tight_layout()
    plt.savefig(args.output, dpi=200, bbox_inches="tight")
    print(f"Figura guardada en {args.output}")


if __name__ == "__main__":
    main()
