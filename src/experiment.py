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
from sklearn.model_selection import GroupKFold, cross_val_score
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
from strongGPDataType import filterData, histdata, rawImage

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
# COGP_FRESH=1 ignora un checkpoint existente y parte de cero (run.py --force).
FRESH = os.environ.get("COGP_FRESH", "0") == "1"
# COGP_SVM_PRIMAL=1 resuelve el mismo LinearSVC en su forma primal
# (dual=False): mismo modelo, converge en ~40% del tiempo en KTH. Por
# defecto se usa el dual, como el código original (run.py --svm-primal).
SVM_PRIMAL = os.environ.get("COGP_SVM_PRIMAL", "0") == "1"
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
CKPT = os.path.join(OUT_DIR, "checkpoint.pickle")

# ---------------------------------------------------------------------------
# Datos
# ---------------------------------------------------------------------------
x_train, y_train, x_test, y_test = datasets.load(DATASET)
# CV agrupada por persona (JAFFE_SI): ninguna persona queda a ambos lados de
# un fold. En el resto, cv=5 como el original.
g_train = datasets.load_groups(DATASET)
CV = GroupKFold(n_splits=5) if g_train is not None else 5
CV_DESC = "GroupKFold(5) por persona" if g_train is not None else "5 folds estratificados"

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
CONV_WEIGHTS = spec.get("conv_weights")
ephs = primitives.ephemerals_for(prims, CONV_WEIGHTS)

problemas = primitives.validate(prims, ephs)
if problemas:
    raise SystemExit(
        f"El pset de la estrategia '{STRATEGY}' no es válido:\n  - "
        + "\n  - ".join(problemas)
    )

# Si la estrategia tiene primitivas que piden la imagen CRUDA (B1), el árbol
# recibe dos argumentos: 'grey' (filterData, lo de siempre) y 'raw'
# (rawImage). Ambos son la misma imagen; la diferencia es solo de TIPO, y es
# lo que impide que un filtro de borde aparezca después de otra operación.
RAW_INPUT = primitives.uses_raw_input(prims)
in_types = [filterData, rawImage] if RAW_INPUT else [filterData]
pset = gp_tree.PrimitiveSetTyped("MAIN", in_types, histdata, prefix="Image")
for p in prims:
    pset.addPrimitive(p.func, list(p.in_types), p.out_type, name=p.name)
if RAW_INPUT:
    pset.renameArguments(ARG0="grey", ARG1="raw")
else:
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
def compile_individual(expr):
    """gp.compile, pero devolviendo SIEMPRE una función de 1 imagen.

    Con 2 argumentos (B1), le pasamos la misma imagen a 'grey' y a 'raw'.
    Así el resto del código (evalTrain, evalTest, feature_length,
    branch_importance) no cambia: sigue llamando func(imagen)."""
    func = gp.compile(expr, pset)
    if RAW_INPUT:
        return lambda img: func(img, img)
    return func


toolbox.register("compile", compile_individual)

# El map paralelo. Con 'multiprocessing' el pool se crea en main(), porque en
# Windows el arranque es por 'spawn': cada worker vuelve a importar este módulo
# y crearía pools anidados si el pool estuviera a nivel de módulo.
if BACKEND == "scoop":
    from scoop import futures
    toolbox.register("mapp", futures.map)
else:
    toolbox.register("mapp", map)


def nuevo_svm():
    return LinearSVC(random_state=0, dual=False) if SVM_PRIMAL else LinearSVC(random_state=0)


def evalTrain(individual):
    try:
        func = toolbox.compile(expr=individual)
        train_tf = [np.asarray(func(x_train[i, :, :])) for i in range(len(y_train))]
        scaler = preprocessing.MinMaxScaler()
        train_norm = scaler.fit_transform(np.asarray(train_tf))
        # random_state fijo: LinearSVC baraja los datos internamente; sin
        # esto, el mismo árbol podía recibir fitness distintos en workers
        # distintos y la corrida no era reproducible.
        lsvm = nuevo_svm()
        accuracy = round(100 * cross_val_score(lsvm, train_norm, y_train, cv=CV,
                                               groups=g_train).mean(), 2)
    except Exception:
        accuracy = 0
    return accuracy,


toolbox.register("evaluate", evalTrain)
toolbox.register("select", tools.selTournament, tournsize=7)
toolbox.register("selectElitism", tools.selBest)
def cxOnePoint_det(ind1, ind2):
    """gp.cxOnePoint de DEAP con UN cambio: los tipos comunes se ordenan por
    nombre antes de sortear. DEAP los guarda en un set de clases, cuyo orden
    depende de direcciones de memoria y cambia entre ejecuciones: con la
    misma semilla salían árboles distintos. La distribución es la misma
    (tipo común elegido al azar uniforme); solo cambia que ahora es
    reproducible."""
    if len(ind1) < 2 or len(ind2) < 2:
        return ind1, ind2
    types1, types2 = {}, {}
    for idx, node in enumerate(ind1[1:], 1):
        types1.setdefault(node.ret, []).append(idx)
    for idx, node in enumerate(ind2[1:], 1):
        types2.setdefault(node.ret, []).append(idx)
    comunes = sorted(set(types1) & set(types2),
                     key=lambda t: getattr(t, "__name__", str(t)))
    if comunes:
        type_ = random.choice(comunes)
        index1 = random.choice(types1[type_])
        index2 = random.choice(types2[type_])
        slice1 = ind1.searchSubtree(index1)
        slice2 = ind2.searchSubtree(index2)
        ind1[slice1], ind2[slice2] = ind2[slice2], ind1[slice1]
    return ind1, ind2


toolbox.register("mate", cxOnePoint_det)
toolbox.register("expr_mut", gp_restrict.genFull, min_=0, max_=6)
toolbox.register("mutate", gp.mutUniform, expr=toolbox.expr_mut, pset=pset)
if CONV_WEIGHTS == "v2":
    toolbox.register("mutate_eph", primitives.mut_ephemeral_v2)
else:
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

    # ---- ¿Hay una corrida guardada que podamos continuar? -----------------
    # El checkpoint guarda TODO lo que la evolución necesita para seguir como
    # si nunca se hubiera detenido: población evaluada, hall of fame, el
    # caché de fitness (hof_store), el logbook y el estado de los generadores
    # aleatorios. Así, extender de 35 a 50 generaciones solo cuesta las 15
    # que faltan.
    estado = None
    if os.path.exists(CKPT) and not FRESH:
        with open(CKPT, "rb") as f:
            estado = pickle.load(f)
        if len(estado["population"]) != POPULATION:
            logging.info("checkpoint con población %d != %d: se ignora y se parte de cero",
                         len(estado["population"]), POPULATION)
            estado = None
        elif estado["gen"] > GENERATIONS:
            raise SystemExit(
                f"El checkpoint ya va en la generación {estado['gen']} y pediste "
                f"{GENERATIONS}. No se recorta una corrida; usa --force si quieres rehacerla.")

    if estado is not None:
        pop, hof = estado["population"], estado["halloffame"]
        hof_store, log_prev = estado["hof_store"], estado["logbook"]
        random.setstate(estado["random_state"])
        np.random.set_state(estado["np_random_state"])
        start_gen, tiempo_previo = estado["gen"] + 1, estado["elapsed_s"]
        gen_reanudada = estado["gen"]
        logging.info("reanudando desde la generación %d hasta la %d", estado["gen"], GENERATIONS)
        print(f"   reanudando desde la generación {estado['gen']}")
    else:
        pop = toolbox.population(POPULATION)
        hof = tools.HallOfFame(10)
        hof_store, log_prev = None, None
        start_gen, tiempo_previo, gen_reanudada = 1, 0.0, None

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

    def guardar_checkpoint(gen, population, halloffame, hof_store_, logbook):
        estado_ = {
            "gen": gen, "population": population, "halloffame": halloffame,
            "hof_store": hof_store_, "logbook": logbook,
            "random_state": random.getstate(),
            "np_random_state": np.random.get_state(),
            "elapsed_s": tiempo_previo + (time.perf_counter() - t0),
        }
        # Escritura atómica: si se corta justo aquí, queda el checkpoint anterior.
        tmp = CKPT + ".tmp"
        with open(tmp, "wb") as f:
            pickle.dump(estado_, f)
        os.replace(tmp, CKPT)

    pop, log = evalGP.eaSimple(SEED, pop, toolbox, CXPB, MUTPB, ELITPB,
                               GENERATIONS, stats=mstats, halloffame=hof, verbose=True,
                               start_gen=start_gen, logbook=log_prev,
                               hof_store=hof_store, checkpoint=guardar_checkpoint)
    train_time = tiempo_previo + (time.perf_counter() - t0)

    if pool is not None:
        pool.close()
        pool.join()

    t1 = time.perf_counter()
    train_tf, test_tf, _, _, test_acc = evalTest(toolbox, hof[0], x_train, y_train,
                                                 x_test, y_test, svm=nuevo_svm())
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
        "train_time_s": train_time,   # wall clock, acumulado si se reanudó
        "resumed_from_gen": gen_reanudada,
        "svm": "LinearSVC(dual=False)" if SVM_PRIMAL else "LinearSVC",
        "cv": CV_DESC,
        "conv_weights": CONV_WEIGHTS or "original",
        "backend": BACKEND,
        "workers": WORKERS if BACKEND != "serial" else 1,
        "test_time_s": test_time,
        "best_tree": tree_summary(hof[0]),
    }
    with open(os.path.join(OUT_DIR, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    # Copia con la generación en el nombre: si después se extiende a 50,
    # quedan metrics_gen35.json y metrics_gen50.json para comparar el test
    # del mejor individuo con uno y otro presupuesto.
    with open(os.path.join(OUT_DIR, f"metrics_gen{GENERATIONS:02d}.json"), "w") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    logging.info("test accuracy %s", test_acc)
    print(f"[{STRATEGY}/{DATASET}/seed {SEED}] "
          f"train={metrics['train_fitness']} test={test_acc} "
          f"nodos={metrics['best_tree']['size']} feats={metrics['n_features']}")


if __name__ == "__main__":
    main()
