#!/usr/bin/env python3
"""
Parámetros por método: COGP (cada estrategia) vs. CNN-5 vs. píxeles + SVM.

Lee results/param_count.csv (python analysis/param_count.py) y escribe:
  results/parametros_por_metodo.csv   tabla por dataset y método
  results/parametros_por_metodo.png   parámetros (escala log) por método y dataset
  results/accuracy_vs_parametros.png  accuracy de test vs. parámetros

Conteo (igual que param_count.py):
  COGP  = pesos de los filtros + escalares del árbol + LinearSVC (n_features·K + K)
  CNN-5 = todos los pesos entrenables (arquitectura de cnn_baseline.py; en KTH
          también la configuración elegida por CV en cnn_sensitivity.py)
  Píxeles + SVM = LinearSVC sobre los píxeles crudos (n_píxeles·K + K)
con K = 1 si hay 2 clases y K = n_clases si hay más.

    python analysis/plot_parametros.py
"""
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
BAS = os.path.join(RES, "baselines")
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "analysis"))

import datasets  # noqa: E402
from param_count import params_cnn5  # noqa: E402

AZUL, CORAL, CELESTE = "#2B5DDF", "#FF5757", "#8DA1FF"
CNN, PIX = "#3A3A3A", "#9A9A9A"
TINTA, SUAVE, GRILLA = "#222222", "#6B6B6B", "#E3E3E3"
plt.rcParams.update({"font.family": "Arial", "font.size": 12, "axes.edgecolor": "#BBBBBB",
                     "axes.labelcolor": TINTA, "xtick.color": SUAVE, "ytick.color": SUAVE})

DATASETS = ["FEI_1", "JAFFE", "JAFFE_SI", "KTH"]
TITULO = {"FEI_1": "FEI_1", "JAFFE": "JAFFE", "JAFFE_SI": "JAFFE_SI", "KTH": "KTH-TIPS"}
ESTRATEGIAS = ["A", "A_mo", "A_nsga", "Aw", "B", "B1", "C", "C1", "D", "Dw", "E", "H"]
CNN_ELEGIDA_KTH = 7_280_266  # f32-64_k5_d256_adam (cnn5_KTH_sens_seleccionada.csv)


def fmt(n):
    if n >= 1e6:
        return f"{n / 1e6:.1f} M"
    if n >= 1e3:
        return f"{n / 1e3:.1f} k" if n < 1e4 else f"{n / 1e3:.0f} k"
    return f"{n:.0f}"


def tabla():
    pc = pd.read_csv(os.path.join(RES, "param_count.csv"))
    runs = pd.read_csv(os.path.join(RES, "summary_runs.csv"))
    pix = pd.read_csv(os.path.join(BAS, "pixels.csv"))
    pix = pix[(pix.metodo == "LinearSVC") & pix.escalado.str.startswith("COGP")].set_index("dataset")
    filas = []
    for ds in DATASETS:
        cfg = datasets.DATASETS[ds]
        alto, ancho = cfg["image_size"]
        k = 1 if cfg["n_classes"] == 2 else cfg["n_classes"]
        cnn_p = params_cnn5(alto, ancho, cfg["n_classes"])
        cnn_csv = "cnn5_KTH_sens_seleccionada.csv" if ds == "KTH" else f"cnn5_{ds}.csv"
        cnn_acc = pd.read_csv(os.path.join(BAS, cnn_csv)).test_accuracy
        for s in ESTRATEGIAS:
            g = pc[(pc.dataset == ds) & (pc.strategy == s)]
            if g.empty:
                continue
            filas.append(dict(dataset=ds, metodo=f"COGP {s}", familia="COGP", n=len(g),
                              test=runs[(runs.dataset == ds) & (runs.strategy == s)].test_accuracy.mean(),
                              param_arbol=g.param_arbol.median(), param_svm=g.param_svm.median(),
                              param_total=g.param_total.median(), param_min=g.param_total.min(),
                              param_max=g.param_total.max(), nodos=g.nodos.median()))
        filas.append(dict(dataset=ds, metodo="Píxeles + SVM", familia="Píxeles", n=1, test=pix.loc[ds, "test"],
                          param_total=alto * ancho * k + k, param_min=np.nan, param_max=np.nan))
        if ds == "KTH":
            base = pd.read_csv(os.path.join(BAS, "cnn5_KTH.csv")).test_accuracy
            filas.append(dict(dataset=ds, metodo="CNN-5 original", familia="CNN", n=len(base),
                              test=base.mean(), param_total=cnn_p))
            filas.append(dict(dataset=ds, metodo="CNN-5 elegida por CV", familia="CNN", n=len(cnn_acc),
                              test=cnn_acc.mean(), param_total=CNN_ELEGIDA_KTH))
            aug = pd.read_csv(os.path.join(BAS, "cnn5_KTH_diag.csv"))
            aug = aug[aug.condicion == "aug"].test_accuracy
            filas.append(dict(dataset=ds, metodo="CNN-5 + aumento de datos", familia="CNN", n=len(aug),
                              test=aug.mean(), param_total=CNN_ELEGIDA_KTH))
        else:
            filas.append(dict(dataset=ds, metodo="CNN-5", familia="CNN", n=len(cnn_acc),
                              test=cnn_acc.mean(), param_total=cnn_p))
    t = pd.DataFrame(filas)
    cogp_med = t[t.familia == "COGP"].groupby("dataset").param_total.median()
    t["veces_menos_que_cnn"] = np.nan
    for ds in DATASETS:
        cnn_max = t[(t.dataset == ds) & (t.familia == "CNN")].param_total.min()
        m = (t.dataset == ds) & (t.familia != "CNN")
        t.loc[m, "veces_menos_que_cnn"] = cnn_max / t.loc[m, "param_total"]
    t["cogp_mediana_dataset"] = t.dataset.map(cogp_med)
    out = os.path.join(RES, "parametros_por_metodo.csv")
    t.round(2).to_csv(out, index=False)
    return t, out


def eje(v, _=None):
    for base, suf in ((1e6, " M"), (1e3, " k")):
        if v >= base:
            return f"{v / base:g}{suf}"
    return f"{v:g}"


def log_eje(ax):
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(FuncFormatter(eje))
    ax.grid(axis="x", color=GRILLA, linewidth=0.8, zorder=0)
    for lado in ("top", "right"):
        ax.spines[lado].set_visible(False)
    ax.tick_params(length=0)


def fig_por_metodo(t):
    filas = [f"COGP {s}" for s in ESTRATEGIAS] + ["Píxeles + SVM", "CNN-5", "CNN-5 elegida por CV"]
    y = {f: len(filas) - 1 - i for i, f in enumerate(filas)}
    fig, axes = plt.subplots(1, 4, figsize=(16, 6.6), sharey=True)
    pc = pd.read_csv(os.path.join(RES, "param_count.csv"))
    for ax, ds in zip(axes, DATASETS):
        sub = t[t.dataset == ds]
        for _, f in sub.iterrows():
            nombre = "CNN-5" if f.metodo == "CNN-5 original" else f.metodo
            if nombre not in y:
                continue
            yy = y[nombre]
            if f.familia == "COGP":
                g = pc[(pc.dataset == ds) & (pc.strategy == f.metodo.split(" ")[1])]
                ax.scatter(g.param_total, np.full(len(g), yy), s=14, color=CELESTE, alpha=0.6, linewidths=0, zorder=2)
                ax.scatter(f.param_total, yy, s=70, color=AZUL, zorder=3)
                ax.scatter(f.param_arbol, yy, s=40, facecolor="white", edgecolor=AZUL, lw=1.5, zorder=3)
            elif f.familia == "CNN":
                ax.scatter(f.param_total, yy, s=90, color=CNN, zorder=3)
                ax.text(f.param_total, yy + 0.45, fmt(f.param_total), ha="center", fontsize=10.5,
                        color=TINTA, fontweight="bold")
            else:
                ax.scatter(f.param_total, yy, s=60, marker="D", color=PIX, zorder=3)
        med = sub[sub.familia == "COGP"].param_total.median()
        cnn = sub[sub.familia == "CNN"].param_total.min()
        ax.set_title(TITULO[ds], fontsize=14, fontweight="bold", color=TINTA, loc="left", pad=26)
        ax.text(0, 1.02, f"CNN-5 / COGP (mediana) = {cnn / med:,.0f}×".replace(",", "."),
                transform=ax.transAxes, fontsize=11, color=AZUL, va="bottom")
        ax.set_xlim(10, 3e7)
        log_eje(ax)
    axes[0].set_yticks(list(y.values()))
    axes[0].set_yticklabels(list(y.keys()), fontsize=11.5, color=TINTA)
    axes[0].set_ylim(-0.7, len(filas) - 0.3)
    h = [plt.Line2D([], [], marker="o", ls="", color=AZUL, ms=8, label="COGP: árbol + SVM (mediana)"),
         plt.Line2D([], [], marker="o", ls="", color=CELESTE, ms=5, label="COGP: una corrida"),
         plt.Line2D([], [], marker="o", ls="", mfc="white", mec=AZUL, ms=7, label="COGP: solo el árbol"),
         plt.Line2D([], [], marker="D", ls="", color=PIX, ms=7, label="Píxeles + SVM"),
         plt.Line2D([], [], marker="o", ls="", color=CNN, ms=9, label="CNN-5 (pesos entrenables)")]
    fig.legend(handles=h, loc="lower center", ncol=5, frameon=False, fontsize=11, bbox_to_anchor=(0.5, -0.04))
    fig.supxlabel("Número de parámetros (escala logarítmica)", fontsize=12, color=TINTA, y=0.04)
    fig.tight_layout(rect=(0, 0.06, 1, 1), w_pad=1.5)
    out = os.path.join(RES, "parametros_por_metodo.png")
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out


def fig_accuracy(t):
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.9))
    for ax, ds in zip(axes, DATASETS):
        sub = t[t.dataset == ds]
        c = sub[sub.familia == "COGP"]
        ax.scatter(c.param_total, c.test, s=55, color=AZUL, zorder=3, label="COGP (una estrategia)")
        p = sub[sub.familia == "Píxeles"].iloc[0]
        ax.scatter(p.param_total, p.test, s=60, marker="D", color=PIX, zorder=3, label="Píxeles + SVM")
        for _, f in sub[sub.familia == "CNN"].iterrows():
            hueco = "aumento" in f.metodo
            ax.scatter(f.param_total, f.test, s=80, color="white" if hueco else CNN, edgecolor=CNN, lw=2, zorder=3)
            etiqueta = {"CNN-5 + aumento de datos": "CNN-5 + aumento", "CNN-5 elegida por CV": "elegida por CV"}.get(
                f.metodo, "CNN-5")
            dy = {"elegida por CV": 9, "CNN-5": -9}.get(etiqueta, 0) if ds == "KTH" else 0
            ax.annotate(etiqueta, (f.param_total, f.test), xytext=(-10, dy), textcoords="offset points",
                        ha="right", va="center", fontsize=9.5, color=SUAVE)
        lo = min(sub.test.min(), 30) - 3
        ax.set_ylim(lo, 100)
        ax.set_xlim(100, 3e7)
        ax.set_title(TITULO[ds], fontsize=14, fontweight="bold", color=TINTA, loc="left")
        log_eje(ax)
        ax.grid(axis="y", color=GRILLA, linewidth=0.8, zorder=0)
    axes[0].set_ylabel("Accuracy de test (%)")
    h = [plt.Line2D([], [], marker="o", ls="", color=AZUL, ms=8, label="COGP: una estrategia (mediana de parámetros, test medio)"),
         plt.Line2D([], [], marker="D", ls="", color=PIX, ms=7, label="Píxeles + SVM"),
         plt.Line2D([], [], marker="o", ls="", color=CNN, ms=9, label="CNN-5"),
         plt.Line2D([], [], marker="o", ls="", mfc="white", mec=CNN, mew=2, ms=9, label="CNN-5 con aumento de datos")]
    fig.legend(handles=h, loc="lower center", ncol=4, frameon=False, fontsize=11, bbox_to_anchor=(0.5, -0.06))
    fig.supxlabel("Número de parámetros (escala logarítmica)", fontsize=12, color=TINTA, y=0.06)
    fig.tight_layout(rect=(0, 0.08, 1, 1), w_pad=1.5)
    out = os.path.join(RES, "accuracy_vs_parametros.png")
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out


def main():
    t, csv = tabla()
    print("Escrito", csv)
    cols = ["dataset", "metodo", "n", "test", "param_arbol", "param_svm", "param_total", "veces_menos_que_cnn"]
    print(t[cols].round(1).to_string(index=False))
    print("Guardado", fig_por_metodo(t))
    print("Guardado", fig_accuracy(t))


if __name__ == "__main__":
    main()
