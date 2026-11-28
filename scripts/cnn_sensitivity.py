#!/usr/bin/env python3
"""
Sensibilidad de la CNN-5 a lo que el paper (Bi et al., CEC 2019) NO especifica.

Fijo (lo que el paper sí dice): conv-conv-pool-densa-densa, dropout 0.25 tras
el pooling y 0.5 tras la primera densa, ReLU, entropía cruzada, batch 128,
500 épocas.

Barrido (lo que el paper no dice): nº de filtros, lado del kernel, tamaño de la
primera densa y optimizador. La configuración de cnn_baseline.py (32/64, 3x3,
128, Adadelta) es una de las del barrido.

Protocolo, sin mirar el test para elegir:
  1. cv:          cada configuración se evalúa con CV estratificada de 5 folds
                  SOLO sobre train (una semilla por fold).
  2. seleccionada: la configuración con mejor CV media se entrena con todo el
                  train y 30 semillas, y se reporta su test (como el paper).
  3. test_todas:  (informativo, NO se usa para elegir) test de cada
                  configuración con pocas semillas: muestra el rango de
                  resultados que cabe dentro de lo que el paper deja abierto.

Escribe results/baselines/cnn5_<dataset>_sens_{cv,test_todas,seleccionada}.csv.
Es reanudable: salta las filas que ya están en los CSV.

    python scripts/cnn_sensitivity.py -d KTH                     # todo (~1 h en GPU)
    python scripts/cnn_sensitivity.py -d KTH --epochs 5 --quick  # prueba
"""

import argparse
import itertools
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import StratifiedKFold

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

import datasets  # noqa: E402

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

GRID = {
    "filtros": [(16, 32), (32, 64), (64, 128)],
    "kernel": [3, 5],
    "densa": [128, 256],
    "optim": ["adadelta", "adam"],
}
BASE = {"filtros": (32, 64), "kernel": 3, "densa": 128, "optim": "adadelta"}  # cnn_baseline.py


class CNN5(nn.Module):
    def __init__(self, alto, ancho, n_clases, filtros, kernel, densa):
        super().__init__()
        f1, f2 = filtros
        self.features = nn.Sequential(
            nn.Conv2d(1, f1, kernel_size=kernel), nn.ReLU(),
            nn.Conv2d(f1, f2, kernel_size=kernel), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout(0.25),
        )
        r = 2 * (kernel - 1)
        plano = f2 * ((alto - r) // 2) * ((ancho - r) // 2)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(plano, densa), nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(densa, n_clases),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def clave(cfg):
    f1, f2 = cfg["filtros"]
    return f"f{f1}-{f2}_k{cfg['kernel']}_d{cfg['densa']}_{cfg['optim']}"


def configuraciones():
    nombres = list(GRID)
    for valores in itertools.product(*(GRID[n] for n in nombres)):
        yield dict(zip(nombres, valores))


def accuracy(modelo, x, y):
    modelo.eval()
    with torch.no_grad():
        pred = torch.cat([modelo(x[i:i + 256]).argmax(1) for i in range(0, len(x), 256)])
    return 100.0 * (pred == y).float().mean().item()


def entrenar(cfg, x_tr, y_tr, x_ev, y_ev, seed, epochs, batch=128):
    torch.manual_seed(seed)
    np.random.seed(seed)
    gen = torch.Generator().manual_seed(seed)
    n_clases = int(max(y_tr.max(), y_ev.max())) + 1
    modelo = CNN5(x_tr.shape[2], x_tr.shape[3], n_clases,
                  cfg["filtros"], cfg["kernel"], cfg["densa"]).to(DEVICE)
    if cfg["optim"] == "adadelta":
        opt = torch.optim.Adadelta(modelo.parameters(), lr=1.0)
    else:
        opt = torch.optim.Adam(modelo.parameters(), lr=1e-3)
    criterio = nn.CrossEntropyLoss()
    n = len(y_tr)
    t0 = time.perf_counter()
    for _ in range(epochs):
        modelo.train()
        orden = torch.randperm(n, generator=gen).to(DEVICE)
        for i in range(0, n, batch):
            idx = orden[i:i + batch]
            opt.zero_grad()
            criterio(modelo(x_tr[idx]), y_tr[idx]).backward()
            opt.step()
    return {"acc": round(accuracy(modelo, x_ev, y_ev), 2),
            "train_acc": round(accuracy(modelo, x_tr, y_tr), 2),
            "tiempo_s": round(time.perf_counter() - t0, 1),
            "n_params": sum(p.numel() for p in modelo.parameters())}


def a_tensor(x):
    return torch.tensor(np.asarray(x, dtype=np.float32) / 255.0).unsqueeze(1).to(DEVICE)


def a_labels(y):
    return torch.tensor(np.asarray(y), dtype=torch.long).to(DEVICE)


class CSV:
    """Agrega filas a un CSV y permite saltar las ya hechas (reanudable)."""

    def __init__(self, ruta, llaves):
        self.ruta, self.llaves = ruta, llaves
        self.hechas = set()
        if os.path.exists(ruta):
            df = pd.read_csv(ruta)
            self.hechas = {tuple(str(v) for v in f) for f in df[llaves].itertuples(index=False)}

    def ya(self, **kw):
        return tuple(str(kw[k]) for k in self.llaves) in self.hechas

    def agregar(self, fila):
        pd.DataFrame([fila]).to_csv(self.ruta, mode="a", index=False,
                                    header=not os.path.exists(self.ruta))
        self.hechas.add(tuple(str(fila[k]) for k in self.llaves))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-d", "--dataset", default="KTH")
    ap.add_argument("--epochs", type=int, default=500)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seeds-final", default="1-30", help="semillas de la configuración elegida")
    ap.add_argument("--seeds-todas", type=int, default=3,
                    help="semillas por configuración en el test informativo (0 = no correrlo)")
    ap.add_argument("--quick", action="store_true", help="solo 2 configuraciones y 2 folds")
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "results", "baselines"))
    args = ap.parse_args()

    a, b = (args.seeds_final.split("-") + [None])[:2]
    seeds_final = list(range(int(a), int(b) + 1)) if b else [int(a)]
    cfgs = list(configuraciones())
    if args.quick:
        cfgs = [BASE, {**BASE, "optim": "adam"}]
        args.folds, seeds_final, args.seeds_todas = 2, seeds_final[:2], 1

    sufijo = f"_ep{args.epochs}" if args.epochs != 500 else ""
    base = os.path.join(args.out_dir, f"cnn5_{args.dataset}_sens")
    os.makedirs(args.out_dir, exist_ok=True)

    x_tr, y_tr, x_te, y_te = datasets.load(args.dataset)
    y_tr, y_te = np.asarray(y_tr), np.asarray(y_te)
    xt, yt, xe, ye = a_tensor(x_tr), a_labels(y_tr), a_tensor(x_te), a_labels(y_te)
    print(f"CNN-5 sensibilidad en {args.dataset} ({DEVICE}): train {tuple(xt.shape)}, "
          f"test {tuple(xe.shape)}, {len(cfgs)} configuraciones, {args.epochs} épocas")

    # 1. CV solo sobre train
    cv = CSV(f"{base}_cv{sufijo}.csv", ["config", "fold"])
    skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=0)
    for cfg in cfgs:
        for fold, (i_a, i_v) in enumerate(skf.split(np.zeros(len(y_tr)), y_tr)):
            if cv.ya(config=clave(cfg), fold=fold):
                continue
            ia, iv = torch.tensor(i_a, device=DEVICE), torch.tensor(i_v, device=DEVICE)
            r = entrenar(cfg, xt[ia], yt[ia], xt[iv], yt[iv], seed=fold + 1, epochs=args.epochs)
            cv.agregar({"dataset": args.dataset, "config": clave(cfg), "fold": fold,
                        "es_base": cfg == BASE, "cv_acc": r["acc"], "train_acc": r["train_acc"],
                        "tiempo_s": r["tiempo_s"], "n_params": r["n_params"]})
            print(f"  cv {clave(cfg):28s} fold {fold}: {r['acc']:6.2f}  ({r['tiempo_s']:.0f} s)")

    dcv = pd.read_csv(cv.ruta)
    dcv = dcv[dcv.config.isin([clave(c) for c in cfgs])]
    resumen = dcv.groupby("config").cv_acc.agg(["mean", "std"]).sort_values("mean", ascending=False)
    print("\nCV en train por configuración:\n" + resumen.round(2).to_string())
    elegida = next(c for c in cfgs if clave(c) == resumen.index[0])
    print(f"\nElegida por CV: {clave(elegida)}  (base: {clave(BASE)})")

    # 2. Configuración elegida: todo el train, 30 semillas, test
    sel = CSV(f"{base}_seleccionada{sufijo}.csv", ["config", "seed"])
    for seed in seeds_final:
        if sel.ya(config=clave(elegida), seed=seed):
            continue
        r = entrenar(elegida, xt, yt, xe, ye, seed=seed, epochs=args.epochs)
        sel.agregar({"method": "CNN5", "dataset": args.dataset, "config": clave(elegida),
                     "seed": seed, "test_accuracy": r["acc"], "train_accuracy": r["train_acc"],
                     "tiempo_s": r["tiempo_s"], "n_params": r["n_params"]})
        print(f"  elegida semilla {seed:>2}: test {r['acc']:6.2f}")

    # 3. Informativo: test de todas las configuraciones (no se usa para elegir)
    if args.seeds_todas:
        tod = CSV(f"{base}_test_todas{sufijo}.csv", ["config", "seed"])
        for cfg in cfgs:
            for seed in range(1, args.seeds_todas + 1):
                if tod.ya(config=clave(cfg), seed=seed):
                    continue
                r = entrenar(cfg, xt, yt, xe, ye, seed=seed, epochs=args.epochs)
                tod.agregar({"dataset": args.dataset, "config": clave(cfg), "seed": seed,
                             "es_base": cfg == BASE, "test_accuracy": r["acc"],
                             "train_accuracy": r["train_acc"], "tiempo_s": r["tiempo_s"]})
                print(f"  test {clave(cfg):28s} semilla {seed}: {r['acc']:6.2f}")

    ds = pd.read_csv(sel.ruta)
    ds = ds[ds.config == clave(elegida)].test_accuracy
    print(f"\n=> {args.dataset}, elegida por CV ({clave(elegida)}): "
          f"test {ds.mean():.2f} ± {ds.std():.2f} (n={len(ds)})")


if __name__ == "__main__":
    main()
