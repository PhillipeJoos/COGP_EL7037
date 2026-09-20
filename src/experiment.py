"""
Una corrida = (estrategia, dataset, semilla).

IMPORTANTE (SCOOP): el pset y el toolbox DEBEN construirse a nivel de módulo,
porque cada worker de SCOOP importa este archivo de nuevo y necesita que
`creator.Individual` y `toolbox.evaluate` existan antes de deserializar nada.
Por eso la configuración se lee de variables de entorno al importar, y no con
argparse dentro de un main(). `run.py` se encarga de setear esas variables.

Uso directo:
    COGP_STRATEGY=B COGP_DATASET=FEI_1 COGP_SEED=3 \
        python -m scoop -n 8 src/experiment.py
"""

import json
import logging
import operator
import os
import pickle
import random
import sys
import time
import warnings
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from deap import base, creator, tools, gp
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import cross_val_score
from sklearn.svm import LinearSVC
from sklearn import preprocessing

import datasets
import evalGP
import gp_restrict
import gp_tree
import primitives
import strategies
from FEVal_norm_fast import evalTest_fromvector as evalTest
from FEVal_norm_fast import feature_length
from strongGPDataType import filterData, histdata

warnings.filterwarnings("ignore", category=ConvergenceWarning)

# ---------------------------------------------------------------------------
# Configuración (nivel de módulo, ver docstring)
# ---------------------------------------------------------------------------
STRATEGY = os.environ.get("COGP_STRATEGY", "A")
DATASET = os.environ.get("COGP_DATASET", "FEI_1")
SEED = int(os.environ.get("COGP_SEED", "1"))

# 'multiprocessing' (por defecto, funciona en Windows), 'serial' o 'scoop'.
BACKEND = os.environ.get("COGP_BACKEND", "multiprocessing")
WORKERS = int(os.environ.get("COGP_WORKERS", "4"))

POPULATION = int(os.environ.get("COGP_POPULATION", "500"))
GENERATIONS = int(os.environ.get("COGP_GENERATIONS", "50"))
CXPB = float(os.environ.get("COGP_CXPB", "0.5"))
MUTPB = float(os.environ.get("COGP_MUTPB", "0.49"))
ELITPB = float(os.environ.get("COGP_ELITPB", "0.01"))
INIT_MIN_DEPTH = 2
INIT_MAX_DEPTH = 6
MAX_DEPTH = 8

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.environ.get(
    "COGP_OUT_DIR",
    os.path.join(PROJECT_ROOT, "results", STRATEGY, DATASET, f"seed_{SEED:02d}"),
)

# ---------------------------------------------------------------------------
# Datos
# ---------------------------------------------------------------------------
x_train, y_train, x_test, y_test = datasets.load(DATASET)

# ---------------------------------------------------------------------------
# Primitive set según la estrategia
# ---------------------------------------------------------------------------
spec = strategies.get(STRATEGY)
prims = primitives.select(
    include_tags=spec.get("include_tags"),
    exclude_tags=spec.get("exclude_tags"),
    include=spec.get("include"),
    exclude=spec.get("exclude"),
)
ephs = [e for e in primitives.EPHEMERALS]

problemas = primitives.validate(prims, ephs)
if problemas:
    raise SystemExit(
        f"El pset de la estrategia '{STRATEGY}' no es válido:\n  - "
        + "\n  - ".join(problemas)
    )

pset = gp_tree.PrimitiveSetTyped("MAIN", [filterData], histdata, prefix="Image")
for p in prims:
    pset.addPrimitive(p.func, list(p.in_types), p.out_type, name=p.name)
pset.renameArguments(ARG0="grey")
for e in ephs:
    pset.addEphemeralConstant(e.name, e.gen, e.ret_type)

# ---------------------------------------------------------------------------
# Toolbox
# ---------------------------------------------------------------------------
creator.create("FitnessMax", base.Fitness, weights=(1.0,))
creator.create("Individual", gp.PrimitiveTree, fitness=creator.FitnessMax)

toolbox = base.Toolbox()
toolbox.register("expr", gp_restrict.genHalfAndHalfMD, pset=pset,
                 min_=INIT_MIN_DEPTH, max_=INIT_MAX_DEPTH)
toolbox.register("individual", tools.initIterate, creator.Individual, toolbox.expr)
toolbox.register("population", tools.initRepeat, list, toolbox.individual)
toolbox.register("compile", gp.compile, pset=pset)

# El map paralelo. Con 'multiprocessing' el pool se crea en main(), porque en
# Windows el arranque es por 'spawn': cada worker vuelve a importar este módulo
# y crearía pools anidados si el pool estuviera a nivel de módulo.
if BACKEND == "scoop":
    from scoop import futures
    toolbox.register("mapp", futures.map)
else:
    toolbox.register("mapp", map)


def evalTrain(individual):
    try:
        func = toolbox.compile(expr=individual)
        train_tf = [np.asarray(func(x_train[i, :, :])) for i in range(len(y_train))]
        scaler = preprocessing.MinMaxScaler()
        train_norm = scaler.fit_transform(np.asarray(train_tf))
        lsvm = LinearSVC()
        accuracy = round(100 * cross_val_score(lsvm, train_norm, y_train, cv=5).mean(), 2)
    except Exception:
        accuracy = 0
    return accuracy,


toolbox.register("evaluate", evalTrain)
toolbox.register("select", tools.selTournament, tournsize=7)
toolbox.register("selectElitism", tools.selBest)
toolbox.register("mate", gp.cxOnePoint)
toolbox.register("expr_mut", gp_restrict.genFull, min_=0, max_=6)
toolbox.register("mutate", gp.mutUniform, expr=toolbox.expr_mut, pset=pset)
toolbox.register("mutate_eph", gp.mutEphemeral, mode="all")
toolbox.decorate("mate", gp.staticLimit(key=operator.attrgetter("height"), max_value=MAX_DEPTH))
toolbox.decorate("mutate", gp.staticLimit(key=operator.attrgetter("height"), max_value=MAX_DEPTH))


# ---------------------------------------------------------------------------
# Helpers de salida
# ---------------------------------------------------------------------------
def node_names(individual):
    return [getattr(n, "name", str(n)) for n in individual]


def tree_summary(individual):
    nombres = node_names(individual)
    # Guardamos también las aridades: con (nombres, aridades) se reconstruye
    # el árbol para graficarlo sin tener que despicklear el individuo.
    aridades = [getattr(n, "arity", 0) for n in individual]
    return {
        "size": len(individual),
        "depth": individual.height,
        "nodes": nombres,
        "arities": aridades,
        "node_counts": dict(Counter(nombres)),
        "expression": str(individual),
    }


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        filename=os.path.join(OUT_DIR, "run.log"),
        format="%(asctime)-15s  %(message)s",
    )
    logging.info("estrategia=%s dataset=%s seed=%s", STRATEGY, DATASET, SEED)
    logging.info("primitivas (%d): %s", len(prims), [p.name for p in prims])

    random.seed(SEED)
    np.random.seed(SEED)

    pool = None
    if BACKEND == "multiprocessing" and WORKERS > 1:
        import multiprocessing
        pool = multiprocessing.Pool(WORKERS)
        toolbox.register("mapp", pool.map)

    pop = toolbox.population(POPULATION)
    hof = tools.HallOfFame(10)

    stats_fit = tools.Statistics(key=lambda ind: ind.fitness.values)
    stats_size_tree = tools.Statistics(key=len)
    stats_size_feature = tools.Statistics(
        key=lambda ind: feature_length(ind, x_train[1, :, :], toolbox))
    mstats = tools.MultiStatistics(fitness=stats_fit, size_tree=stats_size_tree,
                                   size_feature=stats_size_feature)
    for nombre, f in (("avg", np.mean), ("std", np.std), ("min", np.min), ("max", np.max)):
        mstats.register(nombre, f)

    # perf_counter: con multiprocessing, process_time NO cuenta el tiempo de
    # los hijos y reportarías tiempos absurdamente bajos.
    t0 = time.perf_counter()
    pop, log = evalGP.eaSimple(SEED, pop, toolbox, CXPB, MUTPB, ELITPB,
                               GENERATIONS, stats=mstats, halloffame=hof, verbose=True)
    train_time = time.perf_counter() - t0

    if pool is not None:
        pool.close()
        pool.join()

    t1 = time.perf_counter()
    train_tf, test_tf, _, _, test_acc = evalTest(toolbox, hof[0], x_train, y_train,
                                                 x_test, y_test)
    test_time = time.perf_counter() - t1

    with open(os.path.join(OUT_DIR, "hof.pickle"), "wb") as f:
        pickle.dump(hof[:], f)
    with open(os.path.join(OUT_DIR, "logbook.pickle"), "wb") as f:
        pickle.dump(log, f)

    metrics = {
        "strategy": STRATEGY,
        "strategy_label": spec["label"],
        "dataset": DATASET,
        "seed": SEED,
        "population": POPULATION,
        "generations": GENERATIONS,
        "n_primitives": len(prims),
        "primitives": [p.name for p in prims],
        "train_fitness": hof[0].fitness.values[0],
        "test_accuracy": float(test_acc),
        "n_features": int(train_tf.shape[1]),
        "train_time_s": train_time,   # wall clock
        "backend": BACKEND,
        "workers": WORKERS if BACKEND != "serial" else 1,
        "test_time_s": test_time,
        "best_tree": tree_summary(hof[0]),
    }
    with open(os.path.join(OUT_DIR, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    logging.info("test accuracy %s", test_acc)
    print(f"[{STRATEGY}/{DATASET}/seed {SEED}] "
          f"train={metrics['train_fitness']} test={test_acc} "
          f"nodos={metrics['best_tree']['size']} feats={metrics['n_features']}")


if __name__ == "__main__":
    main()
