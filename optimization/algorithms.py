"""Meta-heuristic optimizers written from scratch.

* Genetic Algorithm (GA)  - population based, global search.
* Hill Climbing (HC)      - local search with random restarts.
* Simulated Annealing (SA)- local search that sometimes accepts worse moves.

All three use the same solution encoding (permutation + doctor genes),
the same neighbourhood / mutation operators and the same evaluation
budget, so the comparison is fair.
"""
from __future__ import annotations

import heapq
import math
import time
from dataclasses import dataclass, field

import numpy as np

from optimization.problem import Schedule, SchedulingProblem


# --------------------------------------------------------------------------
# Baselines (FCFS & heapq Priority Queue)
# --------------------------------------------------------------------------
def fcfs(problem: SchedulingProblem) -> Schedule:
    """First-Come-First-Served baseline (order by arrival time)."""
    order = sorted(range(problem.n), key=lambda i: problem.arrival[i])
    return problem.decode(order)


def priority_queue(problem: SchedulingProblem) -> Schedule:
    """Classic triage queue built with heapq: key = (-priority, arrival time)."""
    heap = [(-int(problem.prio[i]), float(problem.arrival[i]), i) for i in range(problem.n)]
    heapq.heapify(heap)
    order = [heapq.heappop(heap)[2] for _ in range(len(heap))]
    return problem.decode(order)


def greedy_genes(problem: SchedulingProblem, sch: Schedule):
    """Turn a baseline schedule into (order, doctor genes) to seed the GA."""
    order = sorted(range(problem.n), key=lambda i: (sch.start[i], -problem.prio[i]))
    return order, sch.doctor.copy()


@dataclass
class OptResult:
    name: str
    schedule: Schedule
    history: list[float] = field(default_factory=list)       # best cost per step
    mean_history: list[float] = field(default_factory=list)  # GA population mean
    evals_axis: list[int] = field(default_factory=list)      # evaluations at each step
    evaluations: int = 0
    time_s: float = 0.0


# --------------------------------------------------------------------------
# Shared operators
# --------------------------------------------------------------------------
def random_solution(P: SchedulingProblem, rng):
    order = rng.permutation(P.n)
    docs = np.array([rng.choice(el) for el in P.eligible])
    return order, docs


def neighbour(P: SchedulingProblem, order, docs, rng):
    """One random local move: swap, insertion, or doctor re-assignment."""
    order, docs = order.copy(), docs.copy()
    move = rng.random()
    if move < 0.4:                                   # swap two patients
        a, b = rng.choice(P.n, 2, replace=False)
        order[a], order[b] = order[b], order[a]
    elif move < 0.8:                                 # move one patient earlier/later
        a, b = rng.choice(P.n, 2, replace=False)
        x = order[a]
        order = np.insert(np.delete(order, a), b, x)
    else:                                            # change a doctor
        i = rng.integers(P.n)
        docs[i] = rng.choice(P.eligible[i])
    return order, docs


def order_crossover(p1, p2, rng):
    """OX crossover - keeps a slice of parent 1, fills the rest in parent-2 order."""
    n = len(p1)
    a, b = sorted(rng.choice(n, 2, replace=False))
    child = -np.ones(n, int)
    child[a:b + 1] = p1[a:b + 1]
    taken = set(child[a:b + 1].tolist())
    fill = [g for g in p2 if g not in taken]
    idx = [i for i in range(n) if child[i] == -1]
    child[idx] = fill
    return child


# --------------------------------------------------------------------------
# Genetic Algorithm
# --------------------------------------------------------------------------
def genetic_algorithm(P: SchedulingProblem, pop_size=80, generations=250, crossover_rate=0.9,
                      mutation_rate=0.35, doctor_mut_rate=0.05, tournament_k=3, elitism=2,
                      seed_heuristic=False, seed=42, time_limit_s=None) -> OptResult:
    """Steady generational GA with tournament selection, OX crossover,
    uniform crossover on doctor genes, swap/insert mutation and elitism.

    Fitness = objective of the decoded schedule (lower is better).
    ``seed_heuristic`` injects the priority-queue solution into the
    initial population (guarantees the GA is never worse than it).
    """
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    P.evaluations = 0
    pop = [random_solution(P, rng) for _ in range(pop_size)]
    if seed_heuristic:
        pop[0] = tuple(map(np.asarray, greedy_genes(P, priority_queue(P))))
    fit = np.array([P.fitness(o, d) for o, d in pop])
    hist, mean_hist, axis = [fit.min()], [fit.mean()], [P.evaluations]

    for _ in range(generations):
        elite_idx = np.argsort(fit)[:elitism]
        new_pop = [pop[i] for i in elite_idx]
        while len(new_pop) < pop_size:
            # tournament selection
            def pick():
                c = rng.choice(pop_size, tournament_k, replace=False)
                return pop[c[np.argmin(fit[c])]]
            (o1, d1), (o2, d2) = pick(), pick()
            if rng.random() < crossover_rate:
                child_o = order_crossover(o1, o2, rng)
                mask = rng.random(P.n) < 0.5
                child_d = np.where(mask, d1, d2)
            else:
                child_o, child_d = o1.copy(), d1.copy()
            if rng.random() < mutation_rate:
                child_o, child_d = neighbour(P, child_o, child_d, rng)
            # independent per-gene doctor mutation
            for i in np.nonzero(rng.random(P.n) < doctor_mut_rate)[0]:
                child_d[i] = rng.choice(P.eligible[i])
            new_pop.append((child_o, child_d))
        pop = new_pop
        fit = np.array([P.fitness(o, d) for o, d in pop])
        hist.append(min(hist[-1], fit.min()))
        mean_hist.append(fit.mean())
        axis.append(P.evaluations)
        if time_limit_s and time.perf_counter() - t0 > time_limit_s:
            break

    best = pop[int(np.argmin(fit))]
    sch = P.decode(*best)
    return OptResult("Genetic Algorithm" + (" (seeded)" if seed_heuristic else ""), sch,
                     hist, mean_hist, axis, P.evaluations, time.perf_counter() - t0)


# --------------------------------------------------------------------------
# Hill Climbing with random restarts
# --------------------------------------------------------------------------
def hill_climbing(P: SchedulingProblem, max_evals=20000, patience=1500, seed=42) -> OptResult:
    """Stochastic first-improvement hill climbing.  When no improvement is
    found for ``patience`` evaluations (a local optimum), restart from a new
    random solution and keep the global best."""
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    P.evaluations = 0
    cur = random_solution(P, rng)
    cur_f = P.fitness(*cur)
    best, best_f = cur, cur_f
    stall = 0
    hist, axis = [best_f], [P.evaluations]
    while P.evaluations < max_evals:
        cand = neighbour(P, *cur, rng)
        f = P.fitness(*cand)
        if f < cur_f:
            cur, cur_f, stall = cand, f, 0
            if f < best_f:
                best, best_f = cand, f
        else:
            stall += 1
            if stall >= patience:            # random restart
                cur = random_solution(P, rng)
                cur_f, stall = P.fitness(*cur), 0
        if P.evaluations % 100 == 0:
            hist.append(best_f); axis.append(P.evaluations)
    sch = P.decode(*best)
    return OptResult("Hill Climbing", sch, hist, [], axis, P.evaluations, time.perf_counter() - t0)


# --------------------------------------------------------------------------
# Simulated Annealing
# --------------------------------------------------------------------------
def simulated_annealing(P: SchedulingProblem, max_evals=20000, t_start=None, t_end=0.5,
                        seed=42) -> OptResult:
    """Accept a worse neighbour with probability exp(-delta / T).
    T decreases geometrically from ``t_start`` to ``t_end`` over the budget."""
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    P.evaluations = 0
    cur = random_solution(P, rng)
    cur_f = P.fitness(*cur)
    if t_start is None:  # calibrate: typical |delta| of random moves
        deltas = [abs(P.fitness(*neighbour(P, *cur, rng)) - cur_f) for _ in range(30)]
        t_start = max(np.median(deltas), 1.0)
    alpha = (t_end / t_start) ** (1.0 / max_evals)
    T = t_start
    best, best_f = cur, cur_f
    hist, axis = [best_f], [P.evaluations]
    while P.evaluations < max_evals:
        cand = neighbour(P, *cur, rng)
        f = P.fitness(*cand)
        delta = f - cur_f
        if delta < 0 or rng.random() < math.exp(-delta / T):
            cur, cur_f = cand, f
            if f < best_f:
                best, best_f = cand, f
        T *= alpha
        if P.evaluations % 100 == 0:
            hist.append(best_f); axis.append(P.evaluations)
    sch = P.decode(*best)
    return OptResult("Simulated Annealing", sch, hist, [], axis, P.evaluations,
                     time.perf_counter() - t0)
