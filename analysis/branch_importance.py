#!/usr/bin/env python3
"""
Corte de ramas: qué tan robusto es el mejor árbol de una corrida frente a
"apagar" una de sus ramas -- una rama REAL es un argumento directo de un
Root2/3/4 (el único que procesa imágenes de verdad, poolingType), una cadena
completa de convolución/pooling que termina justo antes de concatenarse.

Si la raíz (o algún nivel intermedio) es Root1 -- combina dos sub-programas
que YA son histdata, no imágenes -- no se cuenta como "una rama": se recursa
dentro de cada uno de sus dos hijos hasta encontrar el Root2/3/4 real que los
encabeza. Root1 casi nunca significa menos ramas; normalmente significa dos
(o más) sub-programas completos pegados, cada uno con las suyas.

Se APAGA, no se elimina: el tramo del vector de características final que
aportaba esa rama se reemplaza por ceros (antes de normalizar), el resto del
vector queda intacto, y se reusa el MISMO LinearSVC (mismos pesos, sin
reentrenar). Eso responde "¿cuánto depende el modelo ya entrenado de que
esta rama exista?" -- una pregunta distinta a "¿el árbol podría compensar si
esta rama nunca hubiera existido?" (esa segunda pregunta sí exigiría
reentrenar, porque el vector cambiaría de largo).

OJO: experiment.py nunca guarda el LinearSVC/scaler que produjo el
test_accuracy oficial de metrics.json (evalTest_fromvector los entrena y los
bota). Así que "el SVM congelado" que usa este script es un reentreno
nuestro, una sola vez, sobre las features SIN ablacionar -- no es literalmente
el mismo objeto que generó el número en metrics.json. Por eso el script
imprime su propio baseline junto al de metrics.json: si difieren notoriamente
(LinearSVC no es 100% determinista) tómalo como una señal de que compares con
cautela esa corrida puntual.

A diferencia de collect.py/plot_tree.py, este script SÍ necesita hof.pickle
(no le basta metrics.json), porque necesita el objeto Individual real para
compilar cada rama por separado. Para deserializarlo hay que reconstruir el
mismo pset/creator con el que se entrenó esa corrida -- por eso reusa
strategies.py y primitives.py tal cual los usa experiment.py, no los
reimplementa.

Uso:
    # una corrida
    python analysis/branch_importance.py results/A/FEI_1/seed_01

    # barrido: compara A vs B sobre FEI_1 para las semillas ya corridas
    python analysis/branch_importance.py --sweep -s A B -d FEI_1 \\
        --seeds 1-5,7,13 --plot
"""

import argparse
import json
import os
import pickle
import sys

import numpy as np
import pandas as pd
from deap import base, creator, gp
from scipy import stats
from sklearn import preprocessing
from sklearn.svm import LinearSVC

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src")
sys.path.insert(0, SRC)

import datasets           # noqa: E402
import functionSet as fs  # noqa: E402
import gp_tree             # noqa: E402
import primitives          # noqa: E402
import strategies as st    # noqa: E402
from strongGPDataType import filterData, histdata, rawImage  # noqa: E402

# Paleta de la presentacion (misma que el grafico de composicion por familia
# de operadores): A en rosa, B en azul.
COLORES_ESTRATEGIA = {"A": "#2A6CB0", "B": "#D08A2E", "B1": "#C0392B", "C": "#6E9C4A",
                      "C1": "#2E8B8B", "D": "#A0459C",
                   "Aw": "#7FA6D6", "Dw": "#C98BC5",
                   "E": "#8C6D3F", "H": "#4E5B8F"}
COLOR_DEFECTO = "#cccccc"

# Igual que experiment.py: las clases de DEAP se crean UNA vez por proceso,
# antes de deserializar cualquier hof.pickle (si no existen, pickle.load
# no sabe reconstruir los Individual guardados).
if not hasattr(creator, "FitnessMax"):
    creator.create("FitnessMax", base.Fitness, weights=(1.0,))
if not hasattr(creator, "Individual"):
    creator.create("Individual", gp.PrimitiveTree, fitness=creator.FitnessMax)

_PSET_CACHE = {}
N_AZAR = 200          # repeticiones del control al azar por rama


def pset_toolbox_de(estrategia):
    """Reconstruye el mismo pset/toolbox.compile que usó experiment.py para
    esta estrategia. Cacheado: solo se arma una vez por estrategia por
    proceso (addEphemeralConstant se queja si lo repites con specs distintos,
    y aquí no hace falta -- las mismas 30 semillas de una estrategia
    comparten pset)."""
    if estrategia in _PSET_CACHE:
        return _PSET_CACHE[estrategia]

    spec = st.get(estrategia)
    prims = primitives.select(
        include_tags=spec.get("include_tags"), exclude_tags=spec.get("exclude_tags"),
        include=spec.get("include"), exclude=spec.get("exclude"),
    )
    ephs = primitives.ephemerals_for(prims, spec.get("conv_weights"))
    problemas = primitives.validate(prims, ephs)
    if problemas:
        raise SystemExit(f"pset inválido para estrategia '{estrategia}': {problemas}")

    # Mismo criterio que experiment.py: B1 usa un 2º argumento 'raw'.
    raw_input = primitives.uses_raw_input(prims)
    in_types = [filterData, rawImage] if raw_input else [filterData]
    pset = gp_tree.PrimitiveSetTyped("MAIN", in_types, histdata, prefix="Image")
    for p in prims:
        pset.addPrimitive(p.func, list(p.in_types), p.out_type, name=p.name)
    if raw_input:
        pset.renameArguments(ARG0="grey", ARG1="raw")
    else:
        pset.renameArguments(ARG0="grey")
    for e in ephs:
        pset.addEphemeralConstant(e.name, e.gen, e.ret_type)

    def compile_individual(expr):
        func = gp.compile(expr, pset)
        return (lambda img: func(img, img)) if raw_input else func

    toolbox = base.Toolbox()
    toolbox.register("compile", compile_individual)

    _PSET_CACHE[estrategia] = (pset, toolbox)
    return pset, toolbox


def ramas_del_arbol(individuo, inicio=0):
    """Slices (en la lista prefija del individuo) de cada rama REAL: un
    argumento directo de un Root2/3/4, que es el único que procesa imágenes
    (poolingType) de verdad -- lo que en el paper es una cadena completa de
    convolución/pooling antes de la capa de concatenación.

    Si el nodo en `inicio` es Root1 (combina dos sub-programas que YA son
    histdata, no imágenes), no lo tratamos como "una rama": recursamos
    dentro de cada uno de sus dos hijos, porque ahí puede haber otro Root1
    anidado, o ya el Root2/3/4 real con sus ramas. O sea Root1 casi nunca
    significa "menos ramas" -- normalmente significa "dos sub-programas
    completos pegados", cada uno con las suyas.

    None solo si la raíz (o alguna de estas recursiones) no termina siendo
    ningún Root -- no debería pasar con un pset válido, pero por si acaso
    no se fuerza nada."""
    nodo = individuo[inicio]
    nombre = getattr(nodo, "name", "")

    if nombre == "Root1":
        ramas, pos = [], inicio + 1
        for _ in range(nodo.arity):
            fin = individuo.searchSubtree(pos).stop
            sub_ramas = ramas_del_arbol(individuo, pos)
            if sub_ramas is None:
                return None
            ramas.extend(sub_ramas)
            pos = fin
        return ramas

    if nombre.startswith("Root") and nodo.arity >= 2:
        ramas, pos = [], inicio + 1
        for _ in range(nodo.arity):
            fin = individuo.searchSubtree(pos).stop
            ramas.append(slice(pos, fin))
            pos = fin
        return ramas

    return None


def analizar_corrida(run_dir):
    with open(os.path.join(run_dir, "metrics.json"), encoding="utf-8") as f:
        m = json.load(f)
    estrategia, dataset, seed = m["strategy"], m["dataset"], m["seed"]

    # OJO con el orden: addEphemeralConstant() registra clases (filters3,
    # filters5, filters7, kernelSize, randomD) como atributos del módulo
    # gp_tree. pickle.load() necesita encontrarlas AHÍ para reconstruir los
    # Terminal del individuo -- si building el pset después de deserializar,
    # revienta con "Can't get attribute 'filters7' on module gp_tree".
    _pset, toolbox = pset_toolbox_de(estrategia)

    with open(os.path.join(run_dir, "hof.pickle"), "rb") as f:
        hof = pickle.load(f)
    individuo = hof[0]

    ramas = ramas_del_arbol(individuo)
    if ramas is None:
        print(f"[{run_dir}] raíz = {individuo[0].name}, estructura no reconocida -> se omite.")
        return None

    x_train, y_train, x_test, y_test = datasets.load(dataset)

    # Contribución de cada rama, calculada por separado (misma flatten que
    # usa Root: fs.conVector).
    piezas_train, piezas_test = [], []
    for sl in ramas:
        rama_func = toolbox.compile(expr=gp.PrimitiveTree(individuo[sl]))
        piezas_train.append(np.stack([
            fs.conVector(np.asarray(rama_func(x_train[i, :, :])))
            for i in range(len(y_train))
        ]))
        piezas_test.append(np.stack([
            fs.conVector(np.asarray(rama_func(x_test[j, :, :])))
            for j in range(len(y_test))
        ]))

    vector_train = np.concatenate(piezas_train, axis=1)
    vector_test = np.concatenate(piezas_test, axis=1)

    # Sanity check: reconstruir por ramas debe dar EXACTAMENTE lo mismo que
    # compilar el árbol completo. Si esto falla, el orden/segmentación de
    # las ramas quedó mal calculado -- no seguir sin arreglarlo.
    func_completo = toolbox.compile(expr=individuo)
    referencia = fs.conVector(np.asarray(func_completo(x_test[0, :, :])))
    if not np.allclose(referencia, vector_test[0], atol=1e-6):
        raise RuntimeError(
            f"[{run_dir}] el vector reconstruido rama por rama no calza con "
            f"el árbol completo (orden de ramas mal calculado)."
        )

    scaler = preprocessing.MinMaxScaler().fit(vector_train)
    train_norm = scaler.transform(vector_train)
    test_norm = scaler.transform(vector_test)

    lsvm = LinearSVC(random_state=0)
    lsvm.fit(train_norm, y_train)
    baseline_acc = round(100 * lsvm.score(test_norm, y_test), 2)

    accs, largos, inicio = [], [], 0
    for pieza in piezas_test:
        largo = pieza.shape[1]
        apagado = vector_test.copy()
        apagado[:, inicio:inicio + largo] = 0.0
        accs.append(round(100 * lsvm.score(scaler.transform(apagado), y_test), 2))
        largos.append(largo)
        inicio += largo

    # Control al azar: apagar la MISMA cantidad de features, pero elegidas al
    # azar en todo el vector. Una rama grande baja más la accuracy solo por
    # su tamaño; lo informativo es cuánto MÁS baja que este control.
    # (Apagar = poner 0 en el espacio original, igual que arriba.)
    rng = np.random.RandomState(0)
    n_feats = vector_test.shape[1]
    cero_norm = scaler.transform(np.zeros((1, n_feats)))[0]
    accs_azar = []
    for largo in largos:
        reps = []
        for _ in range(N_AZAR):
            idx = rng.choice(n_feats, size=largo, replace=False)
            apagado = test_norm.copy()
            apagado[:, idx] = cero_norm[idx]
            reps.append(100 * lsvm.score(apagado, y_test))
        accs_azar.append(round(float(np.mean(reps)), 2))

    caidas = [round(baseline_acc - a, 2) for a in accs]
    caidas_azar = [round(baseline_acc - a, 2) for a in accs_azar]
    exceso = [round(c - ca, 2) for c, ca in zip(caidas, caidas_azar)]
    todo_apagado = round(100 * lsvm.score(np.tile(cero_norm, (len(y_test), 1)), y_test), 2)

    resultado = {
        "strategy": estrategia, "dataset": dataset, "seed": seed,
        "n_branches": len(ramas),
        "baseline_acc": baseline_acc, "metrics_test_acc": m["test_accuracy"],
        "branch_accs": accs,
        "min_acc": min(accs), "max_acc": max(accs),
        "mean_acc": round(sum(accs) / len(accs), 2),
        # --- normalización ---
        "n_features": n_feats,
        "branch_lens": largos,
        "branch_accs_random": accs_azar,     # mismo nº de features, al azar
        "branch_drops": caidas,              # baseline - acc al apagar la rama
        "branch_drops_random": caidas_azar,
        "branch_excess": exceso,             # caída de la rama - caída al azar
        "mean_drop": round(float(np.mean(caidas)), 2),
        "mean_drop_random": round(float(np.mean(caidas_azar)), 2),
        "mean_excess": round(float(np.mean(exceso)), 2),
        "max_excess": max(exceso),
        "chance_acc": round(100.0 / len(np.unique(y_train)), 2),
        "all_off_acc": todo_apagado,
    }
    with open(os.path.join(run_dir, "branch_importance.json"), "w") as f:
        json.dump(resultado, f, indent=2)
    return resultado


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
    ap.add_argument("run_dir", nargs="?", help="results/<estrategia>/<dataset>/seed_XX")
    ap.add_argument("--sweep", action="store_true", help="recorre varias corridas")
    ap.add_argument("-s", "--strategies", nargs="+", default=["A", "B"])
    ap.add_argument("-d", "--dataset", default="FEI_1")
    ap.add_argument("--seeds", default="1-30")
    ap.add_argument("--plot", action="store_true")
    ap.add_argument("--out", default=None,
                    help="ruta del CSV (por defecto results/branch_importance_<dataset>.csv)")
    args = ap.parse_args()
    if args.out is None:
        args.out = os.path.join(ROOT, "results", f"branch_importance_{args.dataset}.csv")

    if not args.sweep:
        if not args.run_dir:
            raise SystemExit("Pasa un run_dir, o usa --sweep -s A B -d <dataset> --seeds ...")
        r = analizar_corrida(args.run_dir)
        if r:
            print(f"[{r['strategy']}/{r['dataset']}/seed {r['seed']}] "
                  f"baseline={r['baseline_acc']} (metrics.json={r['metrics_test_acc']})")
            for i, acc in enumerate(r["branch_accs"], 1):
                marca = "  <- la más crítica" if acc == r["min_acc"] else ""
                print(f"  rama {i}/{r['n_branches']}: {acc}{marca}")
            print(f"  resumen: min={r['min_acc']} max={r['max_acc']} mean={r['mean_acc']}")
        return

    filas = []
    for estrategia in args.strategies:
        for seed in parse_seeds(args.seeds):
            run_dir = os.path.join(ROOT, "results", estrategia, args.dataset, f"seed_{seed:02d}")
            if not os.path.exists(os.path.join(run_dir, "metrics.json")):
                print(f"Aviso: no existe {run_dir}, se omite (¿ya corriste ese seed?).")
                continue
            r = analizar_corrida(run_dir)
            if r:
                filas.append(r)

    if not filas:
        raise SystemExit("No se pudo analizar ninguna corrida.")

    df = pd.DataFrame(filas)
    df.to_csv(args.out, index=False)
    print(f"\nEscrito {args.out}\n")

    resumen = df.groupby("strategy")[["min_acc", "mean_acc", "max_acc"]].agg(["mean", "std", "count"])
    print("=== Resumen por estrategia (accuracy tras apagar ramas) ===")
    print(resumen.to_string())

    norm = (df.groupby("strategy")[["n_branches", "baseline_acc", "mean_drop",
                                    "mean_drop_random", "mean_excess", "max_excess"]]
              .agg(["mean", "std"]).round(2))
    print("\n=== Normalizado: caída al apagar una rama vs. apagar al azar el "
          "mismo nº de features ===")
    print(norm.to_string())
    print("mean_excess > 0: las ramas importan más que un conjunto al azar de su tamaño.")

    estrategias = sorted(df.strategy.unique())
    if len(estrategias) == 2:
        a, b = estrategias
        # No pareado: la misma semilla no da la misma población inicial en
        # estrategias con primitivas distintas (ver analysis/stats.py).
        print(f"\n=== Wilcoxon rank-sum, {a} vs {b} ===")
        for metrica in ("min_acc", "mean_acc", "max_acc"):
            x = df[df.strategy == a][metrica]
            y = df[df.strategy == b][metrica]
            if min(len(x), len(y)) < 3:
                print(f"  {metrica}: muy pocas corridas para el test")
                continue
            p = stats.ranksums(x, y).pvalue
            veredicto = "sin diferencia significativa"
            if p < 0.05:
                veredicto = f"{a} más robusto" if x.mean() > y.mean() else f"{b} más robusto"
            print(f"  {metrica}: {a}={x.mean():.2f} {b}={y.mean():.2f} "
                  f"p={p:.4f} n={len(x)}/{len(y)} -> {veredicto}")
    else:
        print("\n(Wilcoxon solo se corre automáticamente al comparar exactamente 2 estrategias.)")

    if args.plot:
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 3, figsize=(13, 4.5), sharey=True)
        for ax, metrica in zip(axes, ("min_acc", "mean_acc", "max_acc")):
            datos = [df[df.strategy == e][metrica].values for e in estrategias]
            caja = ax.boxplot(datos, tick_labels=estrategias, patch_artist=True)
            for parche, estrategia in zip(caja["boxes"], estrategias):
                parche.set_facecolor(COLORES_ESTRATEGIA.get(estrategia, COLOR_DEFECTO))
            for mediana in caja["medians"]:
                mediana.set_color("black")
            ax.set_title(metrica)
            ax.set_ylabel("accuracy tras apagar rama (%)")
        fig.suptitle(f"Robustez de ramas por estrategia -- {args.dataset}")
        plt.tight_layout()
        destino = os.path.join(ROOT, "results", f"branch_importance_{args.dataset}.png")
        plt.savefig(destino, dpi=200)
        print(f"\nFigura en {destino}")


if __name__ == "__main__":
    main()
