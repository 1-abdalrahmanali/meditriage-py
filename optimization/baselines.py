"""Non-AI baselines used to judge the optimizers.

* FCFS            - First-Come-First-Served (order by arrival time).
* Priority Queue  - classic triage queue built with ``heapq``:
                    key = (-priority, arrival time).
Both pick, for each patient, the eligible doctor who can start earliest.
"""
from __future__ import annotations

import heapq

from optimization.problem import Schedule, SchedulingProblem


def fcfs(problem: SchedulingProblem) -> Schedule:
    order = sorted(range(problem.n), key=lambda i: problem.arrival[i])
    return problem.decode(order)


def priority_queue(problem: SchedulingProblem) -> Schedule:
    heap = [(-int(problem.prio[i]), float(problem.arrival[i]), i) for i in range(problem.n)]
    heapq.heapify(heap)
    order = [heapq.heappop(heap)[2] for _ in range(len(heap))]
    return problem.decode(order)


def greedy_genes(problem: SchedulingProblem, sch: Schedule):
    """Turn a baseline schedule into (order, doctor genes) to seed the GA."""
    order = sorted(range(problem.n), key=lambda i: (sch.start[i], -problem.prio[i]))
    return order, sch.doctor.copy()
