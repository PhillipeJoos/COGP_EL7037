#!/usr/bin/env python3
"""
Diagnóstico de la CNN-5 en KTH (feedback del Avance 4: nuestra CNN-5 da ~72.7 y
el paper reporta 82.56; el profe preguntó si los pesos se actualizan bien).

Usa la configuración que eligió la CV en cnn_sensitivity.py (f32-64, 5x5,
densa 256, Adam, 500 épocas, batch 128) y prueba una hipótesis por condición:

  base     control: igual que cnn5_KTH_sens_seleccionada.csv
  aug      aumento de datos: giros de 90° y espejos al azar en cada batch
           (una textura sigue siendo la misma textura girada o reflejada)
  std      estandarización por imagen (media 0, desv. 1): quita las
           diferencias de iluminación entre fotos del mismo material
  aug_std  las dos juntas
  split    base, pero con otra partición train/test de KTH (semillas de
           split 2-5): ¿nuestra partición es más difícil que la del paper?

Todas guardan la pérdida y el accuracy de train/test cada 50 épocas: si la
pérdida baja y el train llega a 100%, los pesos se están actualizando.

El test NO se usa para elegir nada; todo se reporta.
Escribe results/baselines/cnn5_KTH_diag.csv (reanudable).

    python scripts/cnn_kth_diag.py
    python scripts/cnn_kth_diag.py --epochs 5 --seeds 1 --splits 2   # prueba rápida
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import datasets  # noqa: E402
from cnn_sensitivity import CNN5, CSV, DEVICE, accuracy  # noqa: E402

CFG = {"filtros": (32, 64), "kernel": 5, "densa": 256, "optim": "adam"}
HITOS = (50, 100, 200, 300, 400, 500)


def preparar(x, estandarizar):
    x = np.asarray(x, dtype=np.float32) / 255.0
    if estandarizar:
        m = x.mean(axis=(1, 2), keepdims=True)
        s = x.std(axis=(1, 2), keepdims=True)
        x = (x - m) / (s + 1e-6)
    return torch.tensor(x).unsqueeze(1).to(DEVICE)


def aumentar(xb, gen):
    """Giro de 0/90/180/270 grados y espejo horizontal al azar, por imagen."""
    n = xb.shape[0]
    k = torch.randint(0, 4, (n,), generator=gen).to(DEVICE)
    espejo = (torch.rand(n, generator=gen) < 0.5).to(DEVICE)
    out = xb.clone()
    for r in (1, 2, 3):
        m = k == r
        if m.any():
            out[m] = torch.rot90(out[m], r, dims=(2, 3))
    if espejo.any():
        out[espejo] = out[espejo].flip(3)
    return out


def entrenar(x_tr, y_tr, x_te, y_te, seed, epochs, aug, batch=128):
    torch.manual_seed(seed)
    np.random.seed(seed)
    gen = torch.Generator().manual_seed(seed)
    gen_aug = torch.Generator().manual_seed(1000 + seed)
    modelo = CNN5(x_tr.shape[2], x_tr.shape[3], int(y_tr.max()) + 1,
                  CFG["filtros"], CFG["kernel"], CFG["densa"]).to(DEVICE)
    opt = torch.optim.Adam(modelo.parameters(), lr=1e-3)
    criterio = nn.CrossEntropyLoss()
    n, fila, t0 = len(y_tr), {}, time.perf_counter()
    for ep in range(1, epochs + 1):
        modelo.train()
        orden = torch.randperm(n, generator=gen).to(DEVICE)
        suma, cuenta = 0.0, 0
        for i in range(0, n, batch):
            idx = orden[i:i + batch]
            xb = aumentar(x_tr[idx], gen_aug) if aug else x_tr[idx]
            opt.zero_grad()
            perdida = criterio(modelo(xb), y_tr[idx])
            perdida.backward()
            opt.step()
            suma += perdida.item() * len(idx)
            cuenta += len(idx)
        if ep in HITOS or ep == 1:
            fila[f"loss_ep{ep}"] = round(suma / cuenta, 4)
            fila[f"train_ep{ep}"] = round(accuracy(modelo, x_tr, y_tr), 2)
            fila[f"test_ep{ep}"] = round(accuracy(modelo, x_te, y_te), 2)
    fila.update(test_accuracy=round(accuracy(modelo, x_te, y_te), 2),
                train_accuracy=round(accuracy(modelo, x_tr, y_tr), 2),
                tiempo_s=round(time.perf_counter() - t0, 1))
    return fila


def split_kth(seed):
    """Misma receta que prepare_kth.py (48 por clase a train) con otra semilla.
    No toca data/KTH: el GP sigue usando la partición de siempre."""
    import prepare_kth as pk
    X, y, _, _, _ = pk.cargar(os.path.join(ROOT, "data", "KTH_raw"))
    rng = np.random.RandomState(seed)
    es_train = np.zeros(len(y), dtype=bool)
    for c in range(pk.N_CLASSES):
        idx = np.flatnonzero(y == c)
        es_train[rng.choice(idx, size=pk.TRAIN_POR_CLASE, replace=False)] = True
    i_tr = rng.permutation(np.flatnonzero(es_train))
    i_te = rng.permutation(np.flatnonzero(~es_train))
    return X[i_tr], y[i_tr], X[i_te], y[i_te]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=500)
    ap.add_argument("--seeds", type=int, default=10, help="semillas por condición")
    ap.add_argument("--splits", type=int, default=5, help="último split alternativo (2..N)")
    ap.add_argument("--seeds-split", type=int, default=5, help="semillas por split alternativo")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "baselines", "cnn5_KTH_diag.csv"))
    args = ap.parse_args()
    if args.epochs != 500:
        args.out = args.out.replace(".csv", f"_ep{args.epochs}.csv")

    print(f"Dispositivo: {DEVICE}" + (f" ({torch.cuda.get_device_name(0)})" if DEVICE.type == "cuda" else ""))
    csv = CSV(args.out, ["condicion", "split", "seed"])

    trabajos = []
    for cond in ("base", "aug", "std", "aug_std"):
        for s in range(1, args.seeds + 1):
            trabajos.append((cond, 1, s))
    for sp in range(2, args.splits + 1):
        for s in range(1, args.seeds_split + 1):
            trabajos.append(("split", sp, s))

    cache = {}
    for cond, sp, s in trabajos:
        if csv.ya(condicion=cond, split=sp, seed=s):
            continue
        if sp not in cache:
            cache[sp] = datasets.load("KTH") if sp == 1 else split_kth(sp)
        x_tr, y_tr, x_te, y_te = cache[sp]
        est = cond in ("std", "aug_std")
        xt, xe = preparar(x_tr, est), preparar(x_te, est)
        yt = torch.tensor(np.asarray(y_tr), dtype=torch.long).to(DEVICE)
        ye = torch.tensor(np.asarray(y_te), dtype=torch.long).to(DEVICE)
        r = entrenar(xt, yt, xe, ye, s, args.epochs, aug=cond in ("aug", "aug_std"))
        csv.agregar({"condicion": cond, "split": sp, "seed": s, **r})
        print(f"  {cond:8s} split {sp} semilla {s:2d}: test {r['test_accuracy']:6.2f}  "
              f"train {r['train_accuracy']:6.2f}  ({r['tiempo_s']:.0f} s)", flush=True)

    df = pd.read_csv(args.out)
    df["grupo"] = df.condicion
    print("\nResumen (test, media ± desv.):")
    print(df.groupby("grupo").test_accuracy.agg(["mean", "std", "count"]).round(2).to_string())
    print("\nPaper (Bi et al. 2019): 82.56   |   COGP B y C en KTH: 85.9")


if __name__ == "__main__":
    main()
