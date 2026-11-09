#!/usr/bin/env python3
"""
Junta los resultados del experimento multiobjetivo en results/resumen_mo.json,
que es lo que lee analysis/plot_mo.py.

Para A, A_nsga y A_mo (ambos datasets) guarda por corrida: métricas del mejor
árbol, curva por generación (accuracy CV máx/promedio, nodos promedio, puntos
distintos) leída del run.log, y para A_mo el frente final. Guarda además la
población de A_mo en algunas generaciones (pop_objetivos.jsonl) y el resumen de
las corridas descartadas (sin eliminación de duplicados).

    python analysis/collect_mo.py
"""
import glob
import json
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
GENS_HIST = (0, 5, 10, 20, 30, 50)


def load(p):
    # experiment.py escribe los JSON con la codificación por defecto de
    # Windows (cp1252); se prueba esa primero y luego UTF-8.
    for enc in ("cp1252", "utf-8"):
        try:
            with open(p, encoding=enc) as f:
                return json.load(f)
        except UnicodeDecodeError:
            continue
    raise


def curva(log_path, nsga):
    """Una entrada por generación (la última aparición gana: así una corrida
    extendida desde checkpoint queda bien)."""
    out = {}
    if not os.path.exists(log_path):
        return []
    with open(log_path, encoding="cp1252", errors="replace") as f:
        for line in f:
            line = line.replace("\r", "")
            if re.match(r"^\d{4}-\d\d-\d\d [\d:,]+\s+\d+\s", line):
                t = line.split()[2:]
            elif re.match(r"^0\s", line):          # la gen 0 sale sin fecha
                t = line.split()
            else:
                continue
            try:
                g = int(t[0])
                if nsga:   # gen nevals n_front n_unique | avg gen max min ...
                    d = dict(max=float(t[6]), avg=float(t[4]), nuniq=int(t[3]),
                             size=float(t[-8]), nevals=int(t[1]))
                else:      # gen nevals | avg gen max min ...
                    d = dict(max=float(t[4]), avg=float(t[2]), size=float(t[-6]),
                             nevals=int(t[1]))
            except (ValueError, IndexError):
                continue
            out[g] = d
    return [out[g] for g in sorted(out)]


def main():
    res = {"runs": [], "pophist": {}, "descartados": []}
    for s in ("A", "A_nsga", "A_mo"):
        for p in sorted(glob.glob(os.path.join("results", s, "*", "seed_*", "metrics.json"))):
            m, d = load(p), os.path.dirname(p)
            r = dict(strategy=s, dataset=m["dataset"], seed=m["seed"],
                     train=m["train_fitness"], test=m["test_accuracy"],
                     size=m["best_tree"]["size"], depth=m["best_tree"]["depth"],
                     n_features=m["n_features"], time=m["train_time_s"],
                     workers=m.get("workers"), nodes=m["best_tree"]["nodes"],
                     curve=curva(os.path.join(d, "run.log"), s != "A"))
            mo = m.get("multiobjective")
            if mo:
                r["front"] = [dict(train=pt["train_fitness"], size=pt["size"],
                                   test=pt["test_accuracy"], n_features=pt["n_features"],
                                   expr=pt["expression"], nodes=pt["nodes"])
                              for pt in mo["front"]]
                r["selected"] = mo["selected"]
            res["runs"].append(r)
            hp = os.path.join(d, "pop_objetivos.jsonl")
            if s == "A_mo" and os.path.exists(hp):
                gens = {}
                with open(hp) as f:
                    for line in f:
                        j = json.loads(line)
                        if j["gen"] in GENS_HIST:
                            cuenta = {}
                            for a, z in j["obj"]:
                                cuenta[(a, z)] = cuenta.get((a, z), 0) + 1
                            gens[j["gen"]] = [[a, z, c] for (a, z), c in cuenta.items()]
                res["pophist"][f'{m["dataset"]}_{m["seed"]}'] = gens
    for p in sorted(glob.glob(os.path.join("results_descartados", "sin_dedup", "A_mo",
                                           "*", "seed_*", "metrics.json"))):
        m = load(p)
        res["descartados"].append(dict(dataset=m["dataset"], seed=m["seed"],
                                       train=m["train_fitness"], test=m["test_accuracy"],
                                       size=m["best_tree"]["size"]))
    out = os.path.join("results", "resumen_mo.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(res, f)
    print(f"{len(res['runs'])} corridas, {len(res['descartados'])} descartadas -> {out}")


if __name__ == "__main__":
    main()
