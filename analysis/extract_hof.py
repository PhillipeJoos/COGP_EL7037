#!/usr/bin/env python3
"""
Extrae los árboles del Hall of Fame (hof.pickle, top 10) de cada corrida
y los guarda como JSON. No hace falta rehacer ninguna evolución: hof.pickle
ya está en disco desde que corriste run.py.

Reutiliza el mismo truco de tu visualizer.py original (COGPUnpickler): al
despicklear fuera del proceso que los creó, DEAP no encuentra las clases
Ephemeral dinámicas, así que se reconstruyen al vuelo con una interfaz
mínima (alcanza para leer .name y la aridad; no hace falta que sea
ejecutable, solo se usa para análisis estructural).

Requiere que src/gp_tree.py exista (el mismo módulo que usa experiment.py).

Uso:
    # prueba con UNA corrida antes de lanzar el barrido completo
    python analysis/extract_hof.py --one results/A/FEI_1/seed_01

    # todas las corridas bajo results/
    python analysis/extract_hof.py
"""

import argparse
import glob
import json
import os
import pickle
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src")
sys.path.insert(0, SRC)

from deap import base, creator, gp  # noqa: E402
import gp_tree  # noqa: E402  (módulo custom del proyecto, ya usado por experiment.py)

# Deben registrarse con los MISMOS nombres que usa experiment.py, o pickle
# no encuentra la clase al reconstruir los individuos.
if not hasattr(creator, "FitnessMax"):
    creator.create("FitnessMax", base.Fitness, weights=(1.0,))
if not hasattr(creator, "Individual"):
    creator.create("Individual", gp.PrimitiveTree, fitness=creator.FitnessMax)


class HOFUnpickler(pickle.Unpickler):
    """Igual a COGPUnpickler de tu visualizer.py, generalizado a cualquier
    nombre de constante efímera que falte en el módulo gp_tree."""

    def find_class(self, module, name):
        if module == "gp_tree" and not hasattr(gp_tree, name):
            cls = type(name, (gp_tree.Ephemeral,),
                       {"func": staticmethod(lambda: None), "ret": object})
            setattr(gp_tree, name, cls)
        return super().find_class(module, name)


def node_info(individual):
    nombres = [getattr(n, "name", str(n)) for n in individual]
    aridades = [getattr(n, "arity", 0) for n in individual]
    return nombres, aridades


def extract_one(run_dir, force=False):
    src = os.path.join(run_dir, "hof.pickle")
    dst = os.path.join(run_dir, "hof_trees.json")
    if not os.path.exists(src):
        print(f"  [saltado] no existe {src}")
        return False
    if os.path.exists(dst) and not force:
        print(f"  [ya existe] {dst}")
        return True

    with open(src, "rb") as f:
        hof = HOFUnpickler(f).load()  # hof.pickle guarda hof[:], una lista plana

    individuos = []
    for rank, ind in enumerate(hof):
        nombres, aridades = node_info(ind)
        try:
            fitness = ind.fitness.values[0]
        except Exception:
            fitness = None
        individuos.append({"rank": rank, "fitness": fitness,
                           "size": len(ind), "nodes": nombres, "arities": aridades})

    with open(dst, "w") as f:
        json.dump(individuos, f)
    print(f"  ok: {len(individuos)} individuos -> {dst}")
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--one", default=None,
                    help="procesar solo esta carpeta de corrida (para probar antes del barrido)")
    ap.add_argument("--force", action="store_true",
                    help="re-extraer aunque hof_trees.json ya exista")
    args = ap.parse_args()

    if args.one:
        ok = extract_one(args.one, force=True)
        if not ok:
            raise SystemExit(1)
        return

    dirs = sorted(glob.glob(os.path.join(ROOT, "results", "*", "*", "seed_*")))
    if not dirs:
        raise SystemExit("No encontré carpetas results/<estrategia>/<dataset>/seed_XX")

    ok = 0
    for d in dirs:
        print(d)
        ok += bool(extract_one(d, force=args.force))
    print(f"\n{ok}/{len(dirs)} corridas con hof_trees.json")


if __name__ == "__main__":
    main()
