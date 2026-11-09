#!/usr/bin/env python3
"""
Figuras nuevas del Avance 4 (solo leen CSV y metrics.json, segundos, un hilo):

  results/conv_filters_caida.png   caída de CV y de test al poner filtros al azar
                                   (requiere results/conv_filters_importancia.csv,
                                   de conv_filters.py --azar)
  results/conv_pesos_valores.png   valores de los pesos en los mejores árboles:
                                   generador original (A-D) vs. v2 (Dw)
  results/jaffe_si.png             JAFFE_SI: CV por persona y test por estrategia,
                                   contra píxeles y CNN-5

    python analysis/plot_avance4.py
"""

import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")

# Paleta de referencia (slots 1 y 2) y tintas de texto.
AZUL, NARANJA = "#2a78d6", "#eb6834"
TINTA, TINTA2, GRILLA = "#0b0b0b", "#52514e", "#e4e3df"

plt.rcParams.update({
    "font.family": "Arial", "font.size": 13, "axes.edgecolor": TINTA2,
    "axes.labelcolor": TINTA2, "xtick.color": TINTA2, "ytick.color": TINTA2,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.titleweight": "bold", "axes.titlesize": 15, "axes.titlecolor": TINTA,
})


def _grilla(ax):
    ax.yaxis.grid(True, color=GRILLA, linewidth=0.8)
    ax.set_axisbelow(True)


def caida():
    df = pd.read_csv(os.path.join(RESULTS, "conv_filters_importancia.csv"))
    estr = [s for s in ["A", "D", "Dw"] if s in set(df.strategy)]
    dsets = [d for d in ["FEI_1", "JAFFE"] if d in set(df.dataset)]
    fig, axes = plt.subplots(1, len(dsets), figsize=(13, 5.6), sharey=True)
    rng = np.random.default_rng(0)
    w = 0.34
    for ax, ds in zip(np.atleast_1d(axes), dsets):
        for i, s in enumerate(estr):
            g = df[(df.dataset == ds) & (df.strategy == s)]
            for k, (col, color, nombre) in enumerate([("caida", AZUL, "CV"),
                                                       ("caida_test", NARANJA, "test")]):
                x = i + (k - 0.5) * w
                m = g[col].mean()
                ax.bar(x, m, width=w - 0.04, color=color, alpha=0.9,
                       label=(f"Caída de {nombre}" if i == 0 else None), zorder=2)
                jit = rng.uniform(-w * 0.22, w * 0.22, len(g))
                ax.scatter(x + jit, g[col], s=22, color="white", edgecolor=TINTA,
                           linewidth=0.9, zorder=3)
                ax.text(x, max(m, g[col].max()) + 0.6, f"{m:.1f}", ha="center",
                        va="bottom", fontsize=12, color=TINTA, fontweight="bold")
        ax.axhline(0, color=TINTA2, linewidth=1)
        ax.set_xticks(range(len(estr)))
        n = [int(((df.dataset == ds) & (df.strategy == s)).sum()) for s in estr]
        ax.set_xticklabels([f"{s}\n(n = {k})" for s, k in zip(estr, n)])
        ax.set_title(ds, loc="left")
        _grilla(ax)
    axes[0].set_ylabel("Caída al poner filtros al azar\n(puntos de accuracy)")
    axes[0].legend(frameon=False, loc="upper left")
    fig.text(0.01, 0.01, "Barras: media entre árboles (mejor árbol de cada corrida). "
             "Puntos: cada árbol, promedio de 20 sorteos de filtros al azar.",
             fontsize=11, color=TINTA2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    out = os.path.join(RESULTS, "conv_filters_caida.png")
    fig.savefig(out, dpi=200, facecolor="white")
    print("escrito", out)


def pesos():
    orig, v2 = [], []
    for ruta in glob.glob(os.path.join(RESULTS, "*", "*", "seed_*", "metrics.json")):
        with open(ruta, encoding="utf-8") as f:
            m = json.load(f)
        ws = [v for n in m["best_tree"]["nodes"] if n.startswith("[") for v in json.loads(n)]
        (v2 if m.get("conv_weights") == "v2" else orig).extend(ws)
    vals = np.arange(-5, 6)
    fig, ax = plt.subplots(figsize=(11, 5.2))
    w = 0.4
    for k, (datos, color, nombre) in enumerate([
            (orig, AZUL, f"Generador original: A, B, C, D y variantes ({len(orig):,} pesos)"),
            (v2, NARANJA, f"Generador corregido: Dw ({len(v2):,} pesos)")]):
        if not datos:
            continue
        cnt = pd.Series(datos).value_counts().reindex(vals, fill_value=0)
        ax.bar(vals + (k - 0.5) * w, 100 * cnt / cnt.sum(), width=w - 0.04,
               color=color, label=nombre, zorder=2)
    ax.hlines(10, -5.4, 4.4, colors=AZUL, linestyles="--", linewidth=1.3, zorder=3)
    ax.text(4.45, 10, "al azar, −5..4", va="center", fontsize=11, color=AZUL)
    ax.hlines(100 / 11, -5.4, 5.4, colors=NARANJA, linestyles=":", linewidth=1.3, zorder=3)
    ax.set_xticks(vals)
    ax.set_xlabel("Valor del peso")
    ax.set_ylabel("% de los pesos")
    ax.set_xlim(-5.6, 6.3)
    ax.set_ylim(0, 14.5)
    ax.legend(frameon=False, loc="upper left", ncol=2, fontsize=11.5)
    _grilla(ax)
    ax.annotate("el 5 nunca aparece\ncon el generador original", xy=(5 - w / 2, 0.3),
                xytext=(4.8, 12.4), fontsize=11, color=TINTA, ha="center",
                arrowprops=dict(arrowstyle="->", color=TINTA2))
    fig.tight_layout()
    out = os.path.join(RESULTS, "conv_pesos_valores.png")
    fig.savefig(out, dpi=200, facecolor="white")
    print("escrito", out)


def jaffe_si():
    r = pd.read_csv(os.path.join(RESULTS, "summary_runs.csv"))
    r = r[r.dataset == "JAFFE_SI"]
    estr = [s for s in ["A", "B", "C", "D"] if s in set(r.strategy)]
    cnn = pd.read_csv(os.path.join(RESULTS, "baselines", "cnn5_JAFFE_SI.csv")).test_accuracy
    px = pd.read_csv(os.path.join(RESULTS, "baselines", "pixels.csv"))
    px = px[(px.dataset == "JAFFE_SI") & (px.metodo == "LinearSVC")]
    fig, ax = plt.subplots(figsize=(11, 5.6))
    for i, s in enumerate(estr):
        g = r[r.strategy == s]
        for k, (col, color) in enumerate([("train_fitness", AZUL), ("test_accuracy", NARANJA)]):
            x = i + (k - 0.5) * 0.3
            ax.scatter([x] * len(g), g[col], s=46, color=color, edgecolor="white",
                       linewidth=1.5, zorder=3)
            ax.hlines(g[col].mean(), x - 0.11, x + 0.11, color=color, linewidth=3, zorder=4)
    xc = len(estr)
    ax.errorbar(xc + 0.15, cnn.mean(), yerr=cnn.std(), fmt="o", color=NARANJA,
                markersize=8, capsize=6, linewidth=2, zorder=4)
    ax.text(xc + 0.32, cnn.mean(), f"{cnn.mean():.1f} ± {cnn.std():.1f}\n(30 semillas)",
            va="center", fontsize=11, color=TINTA)
    for _, fila in px.iterrows():
        ax.axhline(fila.test, color=TINTA2, linestyle="--", linewidth=1, zorder=1)
        etiqueta = "/255" if "255" in fila.escalado else "MinMax"
        ax.text(xc + 0.85, fila.test + 0.6, f"píxeles + SVM ({etiqueta}): {fila.test:.1f}",
                fontsize=10.5, color=TINTA2, ha="right")
    ax.scatter([], [], color=AZUL, s=46, label="CV por persona (fitness)")
    ax.scatter([], [], color=NARANJA, s=46, label="Test (3 personas nuevas)")
    ax.set_xticks(list(range(len(estr))) + [xc + 0.15])
    ax.set_xticklabels([f"{s}\n(3 semillas)" for s in estr] + ["CNN-5"])
    ax.set_xlim(-0.6, xc + 0.9)
    ax.set_ylabel("Accuracy (%)")
    ax.legend(frameon=False, loc="upper left", ncol=2)
    ax.set_ylim(25, 75)
    _grilla(ax)
    fig.tight_layout()
    out = os.path.join(RESULTS, "jaffe_si.png")
    fig.savefig(out, dpi=200, facecolor="white")
    print("escrito", out)


if __name__ == "__main__":
    caida()
    pesos()
    jaffe_si()
