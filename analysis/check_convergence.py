#!/usr/bin/env python3
"""
¿Qué corridas siguen mejorando al terminar? -> candidatas a extender a 50 gen.

Criterio: una corrida se marca si su fitness máximo (CV de train) subió en
alguna de las últimas `--ventana` generaciones. Si la mejora llegó tan tarde,
no hay evidencia de que ya se haya estancado.

Lee results/<estrategia>/<dataset>/seed_XX/logbook.pickle y al final imprime
el comando de run.py para extender solo las marcadas (continúan desde su
checkpoint, así que cuestan solo las generaciones que faltan).

Uso:
    python analysis/check_convergence.py                 # todo results/
    python analysis/check_convergence.py -s B1 -d FEI_1  # filtrar
    python analysis/check_convergence.py --ventana 5 --hasta 50
"""

import argparse
import glob
import json
import os
import pickle
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def max_por_generacion(logbook):
    return list(logbook.chapters["fitness"].select("max"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-s", "--strategies", nargs="+", default=None)
    ap.add_argument("-d", "--datasets", nargs="+", default=None)
    ap.add_argument("--ventana", type=int, default=5,
                    help="últimas k generaciones en que se mira si hubo mejora")
    ap.add_argument("--hasta", type=int, default=50,
                    help="a cuántas generaciones extender las marcadas")
    ap.add_argument("--workers", type=int, default=7)
    ap.add_argument("--results", default=os.path.join(ROOT, "results"))
    args = ap.parse_args()

    marcadas = defaultdict(list)          # (estrategia, dataset) -> [semillas]
    print(f"{'corrida':<22}{'gen':>4}{'max final':>11}{'últ. mejora':>13}"
          f"{'Δ últimas ' + str(args.ventana):>14}   estado")
    for log_path in sorted(glob.glob(os.path.join(args.results, "*", "*", "seed_*",
                                                  "logbook.pickle"))):
        run_dir = os.path.dirname(log_path)
        seed_dir = os.path.basename(run_dir)
        dataset = os.path.basename(os.path.dirname(run_dir))
        estrategia = os.path.basename(os.path.dirname(os.path.dirname(run_dir)))
        if args.strategies and estrategia not in args.strategies:
            continue
        if args.datasets and dataset not in args.datasets:
            continue

        with open(os.path.join(run_dir, "metrics.json"), encoding="utf-8") as f:
            m = json.load(f)
        if m.get("population") != 500:
            continue                      # corridas de prueba, no cuentan
        with open(log_path, "rb") as f:
            mx = max_por_generacion(pickle.load(f))

        ultima = max((g for g in range(1, len(mx)) if mx[g] > mx[g - 1]), default=0)
        n_gen = len(mx) - 1
        delta = mx[-1] - mx[max(0, n_gen - args.ventana)]
        sigue = n_gen < args.hasta and ultima > n_gen - args.ventana
        estado = "-> EXTENDER" if sigue else ("estancada" if n_gen < args.hasta else "")
        etiqueta = f"{estrategia}/{dataset}/{seed_dir}"
        print(f"{etiqueta:<22}{n_gen:>4}{mx[-1]:>11.2f}{ultima:>13}{delta:>14.2f}   {estado}")
        if sigue:
            marcadas[(estrategia, dataset)].append(int(seed_dir.split("_")[1]))

    if not marcadas:
        print("\nNinguna corrida muestra mejora reciente: no hace falta extender.")
        return
    print("\nPara extender las marcadas (continúan desde su checkpoint):")
    for (estrategia, dataset), semillas in sorted(marcadas.items()):
        s = " ".join(str(x) for x in sorted(semillas))
        print(f'  python run.py -s {estrategia} -d {dataset} --seeds "{s}" '
              f'--generations {args.hasta} --workers {args.workers}')


if __name__ == "__main__":
    main()
