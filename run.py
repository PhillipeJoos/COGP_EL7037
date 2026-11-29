#!/usr/bin/env python3
"""
Lanzador de barridos: estrategias x datasets x semillas.

Ejemplos
--------
    # una corrida de prueba, rápida, sin SCOOP
    python run.py -s A -d FEI_1 --seeds 1 --population 50 --generations 5 --no-scoop

    # el experimento real: 4 estrategias x 1 dataset x 30 semillas
    python run.py -s A B C D -d FEI_1 --seeds 1-30 --workers 8

    # una semilla puntual
    python run.py -s B -d FEI_1 --seeds 7 --workers 8

    # solo lo que falta (no repite corridas con metrics.json ya escrito)
    python run.py -s A B C D -d FEI_1 JAFFE --seeds 1-30 --workers 8

Cada corrida se lanza como SUBPROCESO propio a propósito: DEAP/creator y SCOOP
ensucian el estado global del intérprete, y así una corrida que se cae no
arrastra al resto del barrido.
"""

import argparse
import itertools
import json
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(ROOT, "src")
sys.path.insert(0, SRC)

import datasets as ds          # noqa: E402
import strategies as st        # noqa: E402


def parse_seeds(texto):
    seeds = []
    for parte in texto.replace(",", " ").split():
        if "-" in parte:
            a, b = parte.split("-")
            seeds.extend(range(int(a), int(b) + 1))
        else:
            seeds.append(int(parte))
    return seeds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-s", "--strategies", nargs="+", default=["A"])
    ap.add_argument("-d", "--datasets", nargs="+", default=["FEI_1"])
    ap.add_argument("--seeds", default="1-30")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--population", type=int, default=500)
    ap.add_argument("--generations", type=int, default=50,
                    help="50 por defecto: todas las corridas del proyecto usan 50 "
                         "(antes era 35). Una corrida guardada con menos generaciones "
                         "se extiende desde su checkpoint.")
    ap.add_argument("--svm-primal", action="store_true",
                    help="LinearSVC(dual=False): mismo modelo, mucho más rápido en KTH. "
                         "No usar en FEI_1/JAFFE (sus corridas usan el dual).")
    ap.add_argument("--backend", choices=["multiprocessing", "serial", "scoop"],
                    default="multiprocessing",
                    help="multiprocessing (por defecto, anda en Windows), "
                         "serial (depuración) o scoop (solo Linux/cluster)")
    ap.add_argument("--no-scoop", action="store_true",
                    help="alias de --backend serial")
    ap.add_argument("--force", action="store_true",
                    help="rehace corridas ya completadas DESDE CERO (ignora checkpoints)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--out-root", default=os.path.join(ROOT, "results"),
                    help="Carpeta raíz de salida. Para pruebas rápidas usa otra "
                         "(p.ej. results_smoke) y así nunca se mezclan con los "
                         "resultados reales.")
    args = ap.parse_args()
    if args.no_scoop:
        args.backend = "serial"

    for s in args.strategies:
        st.get(s)
    for d in args.datasets:
        if d not in ds.DATASETS:
            raise SystemExit(f"Dataset '{d}' no registrado en src/datasets.py")

    faltantes = [d for d in args.datasets if d not in ds.available()]
    if faltantes:
        raise SystemExit(
            f"Sin archivos .npy para: {faltantes}. Disponibles ahora: {ds.available()}"
        )

    seeds = parse_seeds(args.seeds)
    combos = list(itertools.product(args.strategies, args.datasets, seeds))
    print(f"{len(combos)} corridas: {args.strategies} x {args.datasets} x {len(seeds)} semillas")

    # skip_local.txt (fuera de git): combinaciones que corre OTRO PC, para no
    # duplicarlas. Una por línea: "estrategia/dataset" o "estrategia/dataset/semilla".
    # Se lee en cada llamada, así sirve aunque ya haya una cola corriendo.
    skip_local = set()
    skip_path = os.path.join(ROOT, os.environ.get("COGP_SKIP_FILE", "skip_local.txt"))
    if os.path.exists(skip_path):
        with open(skip_path, encoding="utf-8") as f:
            skip_local = {l.strip() for l in f if l.strip() and not l.startswith("#")}

    hechas, saltadas, fallidas = 0, 0, []
    for estrategia, dataset, seed in combos:
        if (f"{estrategia}/{dataset}" in skip_local
                or f"{estrategia}/{dataset}/{seed}" in skip_local):
            print(f"   {estrategia}/{dataset}/seed_{seed:02d}: en skip_local.txt (la corre otro PC), salto")
            saltadas += 1
            continue
        out = os.path.join(args.out_root, estrategia, dataset, f"seed_{seed:02d}")
        metrics_path = os.path.join(out, "metrics.json")
        if os.path.exists(metrics_path) and not args.force:
            # Solo se salta si la corrida guardada usó la MISMA configuración.
            # (Así se coló la semilla 1: era la prueba de 50 ind. x 5 gen. y
            # el barrido real la saltaba por tener metrics.json.)
            with open(metrics_path, encoding="utf-8") as f:
                m = json.load(f)
            pop_g, gen_g = m.get("population"), m.get("generations")
            etiqueta = f"{estrategia}/{dataset}/seed_{seed:02d}"
            if pop_g == args.population and gen_g == args.generations:
                saltadas += 1
                continue
            if pop_g == args.population and gen_g > args.generations:
                # Nunca recortar: p.ej. A y B del Avance 2 tienen 50 gen.
                print(f"   {etiqueta}: ya tiene {gen_g} gen (> {args.generations}), "
                      f"se deja como está")
                saltadas += 1
                continue
            if pop_g == args.population:
                print(f"   {etiqueta}: tiene {gen_g} gen, se extiende a {args.generations} "
                      f"(desde el checkpoint si existe)")
            else:
                print(f"   {etiqueta}: guardada con pop={pop_g} gen={gen_g}, "
                      f"se rehace con pop={args.population} gen={args.generations}")

        env = dict(os.environ)
        env.update({
            "COGP_STRATEGY": estrategia,
            "COGP_DATASET": dataset,
            "COGP_SEED": str(seed),
            "COGP_POPULATION": str(args.population),
            "COGP_GENERATIONS": str(args.generations),
            "COGP_OUT_DIR": out,
            "COGP_BACKEND": args.backend,
            "COGP_WORKERS": str(args.workers),
            "COGP_FRESH": "1" if args.force else "0",
            "COGP_SVM_PRIMAL": "1" if args.svm_primal else "0",
            # Sin esto, Python aleatoriza el hash de los strings en cada
            # proceso y la misma semilla NO reproduce la misma corrida
            # (lo comprobamos: 3 corridas con seed 1 daban 3 árboles distintos).
            "PYTHONHASHSEED": env.get("PYTHONHASHSEED", "0"),
            "PYTHONPATH": SRC + os.pathsep + env.get("PYTHONPATH", ""),
        })

        script = os.path.join(SRC, "experiment.py")
        if args.backend == "scoop":
            cmd = [sys.executable, "-m", "scoop", "-n", str(args.workers), script]
        else:
            # multiprocessing y serial corren el script directo; el paralelismo
            # lo maneja experiment.py según COGP_BACKEND/COGP_WORKERS.
            cmd = [sys.executable, script]

        print(f"-> {estrategia}/{dataset}/seed_{seed:02d}")
        if args.dry_run:
            continue

        t0 = time.time()
        r = subprocess.run(cmd, env=env, cwd=ROOT)
        if r.returncode != 0:
            fallidas.append((estrategia, dataset, seed))
            print(f"   FALLÓ (código {r.returncode}), sigo con la siguiente")
        else:
            hechas += 1
            print(f"   ok en {time.time() - t0:.0f}s")

    print(f"\nListas: {hechas} | ya existían: {saltadas} | fallidas: {len(fallidas)}")
    for f in fallidas:
        print("   ", f)


if __name__ == "__main__":
    main()
