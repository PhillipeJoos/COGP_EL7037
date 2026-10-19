import random
from deap import tools
import logging


def varAnd(population, toolbox, cxpb, mutpb):
    offspring = [toolbox.clone(ind) for ind in population]
    new_cxpb = cxpb / (cxpb + mutpb)
    new_mutpb = mutpb / (cxpb + mutpb)
    i = 1
    while i < len(offspring):
        if random.random() < new_cxpb:
            offspring[i - 1], offspring[i] = toolbox.mate(offspring[i - 1], offspring[i])
            del offspring[i - 1].fitness.values, offspring[i].fitness.values
            i = i + 2
        elif random.random() < 0.5:
            offspring[i], = toolbox.mutate(offspring[i])
            del offspring[i].fitness.values
        else:
            offspring[i], = toolbox.mutate_eph(offspring[i])
            del offspring[i].fitness.values
            i = i + 1
    return offspring

def varAndp(population, toolbox, cxpb, mutpb):
    """Part of an evolutionary algorithm applying only the variation part
    (crossover **and** mutation). The modified individuals have their
    fitness invalidated. The individuals are cloned so returned population is
    independent of the input population.

    :param population: A list of individuals to vary.
    :param toolbox: A :class:`~deap.base.Toolbox` that contains the evolution
                    operators.
    :param cxpb: The probability of mating two individuals.
    :param mutpb: The probability of mutating an individual.
    :param elitpb: The probability of mutating an individual.
    :returns: A list of varied individuals that are independent of their
              parents.

    The variation goes as follow. First, the parental population
    :math:`P_\mathrm{p}` is duplicated using the :meth:`toolbox.clone` method
    and the result is put into the offspring population :math:`P_\mathrm{o}`.  A
    first loop over :math:`P_\mathrm{o}` is executed to mate pairs of
    consecutive individuals. According to the crossover probability *cxpb*, the
    individuals :math:`\mathbf{x}_i` and :math:`\mathbf{x}_{i+1}` are mated
    using the :meth:`toolbox.mate` method. The resulting children
    :math:`\mathbf{y}_i` and :math:`\mathbf{y}_{i+1}` replace their respective
    parents in :math:`P_\mathrm{o}`. A second loop over the resulting
    :math:`P_\mathrm{o}` is executed to mutate every individual with a
    probability *mutpb*. When an individual is mutated it replaces its not
    mutated version in :math:`P_\mathrm{o}`. The resulting :math:`P_\mathrm{o}`
    is returned.

    This variation is named *And* beceause of its propention to apply both
    crossover and mutation on the individuals. Note that both operators are
    not applied systematicaly, the resulting individuals can be generated from
    crossover only, mutation only, crossover and mutation, and reproduction
    according to the given probabilities. Both probabilities should be in
    :math:`[0, 1]`.
    """
    offspring = [toolbox.clone(ind) for ind in population]
    new_cxpb=cxpb/(cxpb+mutpb)

    #num_cx=int(new_cxpb*len(offspring))
    #num_mu=len(offspring)-num_cx
    #print(new_cxpb, new_mutpb)
    # Apply crossover and mutation on the offspring
    i = 1
    while i < len(offspring):
        if random.random() < new_cxpb:
            if (offspring[i - 1] == offspring[i]) or pop_compare(offspring[i - 1], offspring[i]):
                offspring[i - 1], = toolbox.mutate(offspring[i - 1])
                offspring[i], = toolbox.mutate(offspring[i])
            else:
                offspring[i - 1], offspring[i] = toolbox.mate(offspring[i - 1], offspring[i])
            del offspring[i - 1].fitness.values, offspring[i].fitness.values
            i = i + 2
        else:
            offspring[i], = toolbox.mutate(offspring[i])
            del offspring[i].fitness.values
            i = i + 1
    return offspring


def eaSimple(randomseed, population, toolbox, cxpb, mutpb, elitpb, ngen , stats=None,
             halloffame=None, verbose=__debug__, start_gen=1, logbook=None,
             hof_store=None, checkpoint=None):
    """This algorithm reproduce the simplest evolutionary algorithm as
    presented in chapter 7 of [Back2000]_.

    :param population: A list of individuals.
    :param toolbox: A :class:`~deap.base.Toolbox` that contains the evolution
                    operators.
    :param cxpb: The probability of mating two individuals.
    :param mutpb: The probability of mutating an individual.
    :param etilpb: The probability of elitism
    :param ngen: The number of generation.
    :param stats: A :class:`~deap.tools.Statistics` object that is updated
                  inplace, optional.
    :param halloffame: A :class:`~deap.tools.HallOfFame` object that will
                       contain the best individuals, optional.
    :param verbose: Whether or not to log the statistics.
    :returns: The final population
    :returns: A class:`~deap.tools.Logbook` with the statistics of the
              evolution

    The algorithm takes in a population and evolves it in place using the
    :meth:`varAnd` method. It returns the optimized population and a
    :class:`~deap.tools.Logbook` with the statistics of the evolution. The
    logbook will contain the generation number, the number of evalutions for
    each generation and the statistics if a :class:`~deap.tools.Statistics` is
    given as argument. The *cxpb* and *mutpb* arguments are passed to the
    :func:`varAnd` function. The pseudocode goes as follow ::

        evaluate(population)
        for g in range(ngen):
            elitismNum
            offspringE=selectElitism(population,elitismNum)
            population = select(population, len(population)-elitismNum)
            offspring = varAnd(population, toolbox, cxpb, mutpb)
            offspring=offspring+offspringE
            evaluate(offspring)
            population = offspring.

    This function expects the :meth:`toolbox.mate`, :meth:`toolbox.mutate`,
    :meth:`toolbox.select` and :meth:`toolbox.evaluate` and :meth::`toolbox.selectElitism`,
     aliases to be
    registered in the toolbox.

    .. [Back2000] Back, Fogel and Michalewicz, "Evolutionary Computation 1 :
       Basic Algorithms and Operators", 2000.

    Reanudación (agregado para el proyecto):
      - checkpoint: función checkpoint(gen, population, halloffame, hof_store,
        logbook) que se llama al terminar cada generación (y la gen 0). La
        usa experiment.py para guardar el estado en disco.
      - start_gen, logbook, hof_store: para continuar una corrida guardada.
        Si logbook viene dado, se asume que la población ya está evaluada y
        se salta la evaluación inicial.
    """
    if logbook is not None:
        # --- reanudando: población ya evaluada, todo viene del checkpoint ---
        if hof_store is None:
            raise ValueError("Para reanudar hay que pasar también hof_store")
        return _loop(population, toolbox, cxpb, mutpb, elitpb, ngen, stats,
                     halloffame, verbose, start_gen, logbook, hof_store, checkpoint)

    logbook = tools.Logbook()
    logbook.header = ['gen', 'nevals'] + (stats.fields if stats else [])
    # Evaluate the individuals with an invalid fitness
    #invalid_ind = [ind for ind in population if not ind.fitness.valid]
    #print(len(invalid_ind))
    #print(toolbox.evaluate(population[0]))
    #print(population[0])
    fitnesses = toolbox.mapp(toolbox.evaluate, population)
    for ind, fit in zip(population, fitnesses):
        ind.fitness.values = fit

    if halloffame is not None:
        halloffame.update(population)
    hof_store = tools.HallOfFame(5 * len(population))
    hof_store.update(population)
    record = stats.compile(population) if stats else {}
    logbook.record(gen=0, nevals=len(population), **record)
    if verbose:
        logging.info(logbook.stream)
    if checkpoint is not None:
        checkpoint(0, population, halloffame, hof_store, logbook)

    return _loop(population, toolbox, cxpb, mutpb, elitpb, ngen, stats,
                 halloffame, verbose, 1, logbook, hof_store, checkpoint)


def _loop(population, toolbox, cxpb, mutpb, elitpb, ngen, stats, halloffame,
          verbose, start_gen, logbook, hof_store, checkpoint):
    """Bucle generacional de eaSimple (sin cambios respecto al original,
    salvo el rango de generaciones y la llamada a checkpoint)."""
    for gen in range(start_gen, ngen + 1):
        #Select the next generation individuals by elitism
        elitismNum=int(elitpb * len(population))
        population_for_eli=[toolbox.clone(ind) for ind in population]
        offspringE = toolbox.selectElitism(population_for_eli, k=elitismNum)
        offspring = toolbox.select(population, len(population)-elitismNum)
        # Vary the pool of individuals
        offspring = varAnd(offspring, toolbox, cxpb, mutpb)
        # add offspring from elitism into current offspring
        #generate the next generation individuals
            
        # Evaluate the individuals with an invalid fitness
        #print(len(invalid_ind))
        for i in offspring:
            ind = 0
            while ind<len(hof_store):
                if i == hof_store[ind]:
                    i.fitness.values = hof_store[ind].fitness.values
                    ind = len(hof_store)
                else:
                    ind+=1
        invalid_ind = [ind for ind in offspring if not ind.fitness.valid]
        fitnesses = toolbox.mapp(toolbox.evaluate, invalid_ind)
        for ind, fit in zip(invalid_ind, fitnesses):
            ind.fitness.values = fit

        offspring[0:0]=offspringE
            
        # Update the hall of fame with the generated
        if halloffame is not None:
            halloffame.update(offspring)
        cop_po = offspring.copy()
        hof_store.update(offspring)
        for i in hof_store:
            cop_po.append(i)
        population[:] = offspring
        # Append the current generation statistics to the logbook
        record = stats.compile(population) if stats else {}
        #print(record)
        logbook.record(gen=gen, nevals=len(offspring), **record)
        #print(record)
        if verbose:
            logging.info(logbook.stream)
        if checkpoint is not None:
            checkpoint(gen, population, halloffame, hof_store, logbook)
    return population, logbook


# ---------------------------------------------------------------------------
# NSGA-II (agregado para las estrategias *_mo del proyecto)
# ---------------------------------------------------------------------------
# Mismo esquema que el NSGA-II de Platypus usado en la Tarea 2 (Deb et al.,
# 2002):
#   1. Selección de padres: torneo binario con el operador <_n (gana el de
#      menor rango de no dominancia; si empatan, el de mayor crowding
#      distance) -> tools.selTournamentDCD.
#   2. Variación: varAnd SIN CAMBIOS (mismo cruce/mutación que eaSimple,
#      con las mismas tasas efectivas ~80/20).
#   3. Reemplazo (mu + lambda): se juntan padres e hijos (2N) y se quedan los
#      N mejores por frentes, truncando el último con crowding distance
#      -> tools.selNSGA2. Este paso es el elitismo de NSGA-II, por eso aquí
#      no se usa elitpb.
# Diferencia declarada respecto de eaSimple (single-objective): el reemplazo
# pasa de generacional con 1% de élite a (mu + lambda).
#
# Se mantiene el caché de fitness (hof_store) del original: un hijo idéntico
# a un individuo ya evaluado hereda su fitness sin volver a entrenar el SVM.
def _buscar_en_cache(offspring, hof_store):
    for i in offspring:
        ind = 0
        while ind < len(hof_store):
            if i == hof_store[ind]:
                i.fitness.values = hof_store[ind].fitness.values
                ind = len(hof_store)
            else:
                ind += 1


def selNSGA2_sin_duplicados(individuals, k):
    """selNSGA2 con eliminación de duplicados en el espacio de objetivos.

    Problema que resuelve (visto en las primeras corridas A_mo/A_nsga): el
    accuracy de CV es discreto y muchos hijos caen en el MISMO punto
    (accuracy, nodos) que un padre. Dos individuos idénticos en objetivos no
    se dominan, así que todas las copias quedan en el frente 1; al juntar
    padres + hijos (2N) el frente 1 solo superaba los N cupos y ningún
    individuo de frentes inferiores sobrevivía. La población colapsaba en
    ~7 generaciones a copias de 2-5 puntos (n_front = 500) y la búsqueda se
    detenía.

    Regla: primero se queda UN individuo por punto distinto del espacio de
    objetivos y se aplica NSGA-II normal sobre esos representantes. Solo si
    hay menos puntos distintos que cupos, el resto se llena con los
    duplicados, también ordenados por NSGA-II. Así los frentes 2, 3, ...
    siempre tienen lugar. (Es la eliminación de duplicados que usan por
    defecto implementaciones como pymoo en problemas discretos.)

    El representante de cada punto es el PRIMERO que aparece en la lista;
    eaNSGA2 pasa hijos + padres, así que a igual fitness se prefiere el hijo
    (deriva neutral: el genotipo nuevo reemplaza al viejo sin perder nada).
    """
    vistos = set()
    unicos, repetidos = [], []
    for ind in individuals:
        clave = tuple(ind.fitness.values)
        if clave in vistos:
            repetidos.append(ind)
        else:
            vistos.add(clave)
            unicos.append(ind)
    if len(unicos) >= k:
        return tools.selNSGA2(unicos, k)
    # Con k = len(unicos) no elimina a nadie: solo asigna rango y crowding,
    # que necesita selTournamentDCD en la generación siguiente.
    elegidos = tools.selNSGA2(unicos, len(unicos))
    return elegidos + tools.selNSGA2(repetidos, k - len(unicos))


def n_puntos_distintos(pop):
    return len({tuple(ind.fitness.values) for ind in pop})


def eaNSGA2(population, toolbox, cxpb, mutpb, ngen, stats=None,
            halloffame=None, verbose=__debug__, start_gen=1, logbook=None,
            hof_store=None, checkpoint=None):
    """NSGA-II con la misma interfaz de reanudación que eaSimple.

    Requiere en el toolbox: evaluate, mate, mutate, mutate_eph, clone, mapp,
    select (= tools.selTournamentDCD) y select_env (= tools.selNSGA2).
    len(population) debe ser múltiplo de 4 (lo exige selTournamentDCD).
    """
    N = len(population)

    def frente_0(pop):
        return tools.sortNondominated(pop, len(pop), first_front_only=True)[0]

    if logbook is None:
        logbook = tools.Logbook()
        logbook.header = ['gen', 'nevals', 'n_front', 'n_unique'] + (stats.fields if stats else [])
        fitnesses = toolbox.mapp(toolbox.evaluate, population)
        for ind, fit in zip(population, fitnesses):
            ind.fitness.values = fit
        # Con k = N no elimina a nadie: solo asigna rango y crowding distance,
        # que necesita el torneo de la primera generación.
        population[:] = toolbox.select_env(population, N)
        if halloffame is not None:
            halloffame.update(population)
        hof_store = tools.HallOfFame(5 * N)
        hof_store.update(population)
        record = stats.compile(population) if stats else {}
        logbook.record(gen=0, nevals=N, n_front=len(frente_0(population)),
                       n_unique=n_puntos_distintos(population), **record)
        if verbose:
            logging.info(logbook.stream)
        if checkpoint is not None:
            checkpoint(0, population, halloffame, hof_store, logbook)
    elif hof_store is None:
        raise ValueError("Para reanudar hay que pasar también hof_store")
    # Al reanudar, el crowding distance viene guardado en el checkpoint
    # (es un atributo de ind.fitness y se serializa con el individuo). No se
    # recalcula a propósito: recalcularlo sobre N y no sobre los 2N de la
    # generación anterior cambiaría los torneos y la corrida reanudada ya no
    # sería idéntica a una sin cortes.

    for gen in range(start_gen, ngen + 1):
        padres = toolbox.select(population, N)
        offspring = varAnd(padres, toolbox, cxpb, mutpb)

        _buscar_en_cache(offspring, hof_store)
        invalid_ind = [ind for ind in offspring if not ind.fitness.valid]
        fitnesses = toolbox.mapp(toolbox.evaluate, invalid_ind)
        for ind, fit in zip(invalid_ind, fitnesses):
            ind.fitness.values = fit

        # Reemplazo (mu + lambda). Hijos primero: a igual fitness, el
        # representante del punto es el hijo (ver selNSGA2_sin_duplicados).
        population[:] = toolbox.select_env(offspring + population, N)

        if halloffame is not None:
            halloffame.update(population)
        hof_store.update(offspring)
        record = stats.compile(population) if stats else {}
        logbook.record(gen=gen, nevals=len(invalid_ind),
                       n_front=len(frente_0(population)),
                       n_unique=n_puntos_distintos(population), **record)
        if verbose:
            logging.info(logbook.stream)
        if checkpoint is not None:
            checkpoint(gen, population, halloffame, hof_store, logbook)
    return population, logbook
