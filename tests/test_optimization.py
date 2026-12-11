"""Unit tests for the OPTIMIZATION module."""
import numpy as np
import pytest

from optimization.algorithms import (
    genetic_algorithm,
    hill_climbing,
    order_crossover,
    simulated_annealing,
)
from optimization.baselines import fcfs, priority_queue
from optimization.problem import (
    CRITICAL_PENALTY,
    Doctor,
    Patient,
    Room,
    SchedulingProblem,
    make_scenario,
)


@pytest.fixture(scope="module")
def P():
    return make_scenario(seed=42)


def check_feasible(P, sch):
    """Hard constraints: specialty, no doctor/room overlap, start >= arrival, resus for critical."""
    for i, p in enumerate(P.patients):
        assert p.specialty in P.doctors[sch.doctor[i]].specialties
        assert sch.start[i] >= p.arrival - 1e-9
        resus = [k for k, r in enumerate(P.rooms) if r.kind == "resus"]
        if p.priority == "Critical":
            assert P.rooms[sch.room[i]].kind == "resus"
        elif len(resus) >= 2:
            assert sch.room[i] != resus[-1], "last resus room is reserved for critical patients"
    for key, n in (("doctor", len(P.doctors)), ("room", len(P.rooms))):
        arr = getattr(sch, key)
        for r in range(n):
            idx = np.nonzero(arr == r)[0]
            iv = sorted((sch.start[i], sch.start[i] + P.service[i]) for i in idx)
            for (s1, e1), (s2, _) in zip(iv, iv[1:]):
                assert s2 >= e1 - 1e-9, f"overlap on {key} {r}"


def test_order_crossover_gives_permutation():
    rng = np.random.default_rng(0)
    for _ in range(50):
        a, b = rng.permutation(12), rng.permutation(12)
        c = order_crossover(a, b, rng)
        assert sorted(c.tolist()) == list(range(12))


def test_baselines_feasible(P):
    for fn in (fcfs, priority_queue):
        check_feasible(P, fn(P))


def test_priority_queue_beats_fcfs(P):
    assert priority_queue(P).cost < fcfs(P).cost


@pytest.mark.parametrize("algo", [
    lambda P: genetic_algorithm(P, pop_size=30, generations=40, seed=1),
    lambda P: hill_climbing(P, max_evals=1500, seed=1),
    lambda P: simulated_annealing(P, max_evals=1500, seed=1),
])
def test_metaheuristics_feasible_and_monotone(P, algo):
    res = algo(P)
    check_feasible(P, res.schedule)
    h = res.history
    assert all(b <= a + 1e-9 for a, b in zip(h, h[1:])), "best-so-far must never increase"
    assert np.isclose(res.schedule.cost, h[-1])


def test_seeded_ga_never_worse_than_priority_queue(P):
    res = genetic_algorithm(P, pop_size=30, generations=30, seed_heuristic=True, seed=3)
    assert res.schedule.cost <= priority_queue(P).cost + 1e-6


def test_ga_improves_on_priority_queue(P):
    res = genetic_algorithm(P, pop_size=60, generations=120, seed=42)
    assert res.schedule.cost < priority_queue(P).cost


def test_reproducible_with_seed(P):
    a = genetic_algorithm(P, pop_size=20, generations=15, seed=7).schedule.cost
    b = genetic_algorithm(P, pop_size=20, generations=15, seed=7).schedule.cost
    assert a == b


def test_critical_penalty_applied():
    pts = [Patient("c", "Critical", "General", 0.0, 10.0), Patient("l", "Low", "General", 0.0, 30.0)]
    P = SchedulingProblem(pts, [Doctor("d", frozenset({"General"}))],
                          [Room("R", "resus"), Room("G", "general")])
    good = P.decode([0, 1], [0, 0])  # critical first: waits 0
    bad = P.decode([1, 0], [0, 0])   # low first: critical waits 30 min
    assert good.cost == pytest.approx(1 * 10)
    assert bad.cost == pytest.approx(10 * 30 + CRITICAL_PENALTY * 25)


def test_specialty_without_doctor_raises():
    with pytest.raises(ValueError):
        SchedulingProblem([Patient("x", "Low", "Neurology", 0, 5)],
                          [Doctor("d", frozenset({"General"}))], [Room("G", "general")])
