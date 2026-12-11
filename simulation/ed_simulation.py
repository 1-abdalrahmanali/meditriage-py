"""PROBABILITY / SIMULATION component - a live emergency department day.

* Arrivals: NON-homogeneous Poisson process (rate changes over the day:
  morning bump, evening peak), sampled with the *thinning* algorithm.
* Every arriving patient is a real row of the dataset; the trained
  Random Forest predicts the priority (the TRUE label is kept only to
  measure the consequences of mis-triage).
* Service times: log-normal, mean depends on the true priority.
* Discrete-event simulation with an event heap (arrival / finish events).
* Dispatch policies compared:
      FCFS, Priority Queue (heapq), GA re-optimization, and
      "Priority Queue (oracle)" = PQ with perfect labels (upper reference).
* GA policy: event-driven re-planning - the waiting queue is RE-OPTIMIZED
  when a patient arrives (``replan_every`` = minimum minutes between two
  routine re-plans, 0 = every arrival) and ALWAYS immediately when a
  CRITICAL patient arrives.
* Room rule shared by all policies: critical patients need a resus room and
  one resus room is kept free for them (non-critical patients may borrow a
  resus room only if the other one stays free).
* After dispatch, A* routes the patient from the triage desk to the
  department they need.

Everything is reproducible through the seed.
"""
from __future__ import annotations

import heapq
import math
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from common.clinical import required_specialty
from common.config import (
    CRITICAL_WAIT_THRESHOLD,
    DATASET_PATH,
    MAX_WAIT,
    PRIORITIES,
    PRIORITY_INDEX,
    SEED,
)
from optimization.algorithms import genetic_algorithm
from optimization.problem import (
    Doctor,
    Patient,
    Room,
    SchedulingProblem,
    default_doctors,
    sample_service_time,
)

POLICIES = ["FCFS", "Priority Queue", "GA re-optimization", "Priority Queue (oracle)"]


def arrival_rate(t_min: float, scale: float = 1.0) -> float:
    """Patients per hour at minute ``t_min`` of the day (two daily peaks)."""
    h = (t_min / 60.0) % 24
    rate = 6.0 + 4.0 * math.exp(-((h - 11) ** 2) / 6) + 8.0 * math.exp(-((h - 19) ** 2) / 8)
    return rate * scale


def poisson_arrivals(rng: np.random.Generator, horizon_min: float, scale: float = 1.0) -> list[float]:
    """Non-homogeneous Poisson process via Lewis-Shedler thinning."""
    lam_max = max(arrival_rate(m, scale) for m in range(0, int(horizon_min), 5)) / 60.0
    t, out = 0.0, []
    while True:
        t += rng.exponential(1.0 / lam_max)  # candidate from homogeneous process
        if t >= horizon_min:
            return out
        if rng.random() < (arrival_rate(t, scale) / 60.0) / lam_max:  # accept w.p. lambda(t)/lambda_max
            out.append(t)


@dataclass
class SimPatient:
    pid: str
    arrival: float
    pred: str             # priority predicted by the ML model
    true: str             # ground-truth priority (evaluation only)
    confidence: float
    specialty: str
    service: float
    features: dict = field(repr=False, default_factory=dict)
    start: float | None = None
    end: float | None = None
    doctor: str | None = None
    room: str | None = None


class EDSimulation:
    """Discrete-event simulation of one ED day under a dispatch policy."""

    def __init__(self, policy: str = "Priority Queue", seed: int = SEED, hours: float = 24.0,
                 load_scale: float = 1.4, replan_every: float = 0.0, ga_pop: int = 30,
                 ga_generations: int = 40, patients: list[SimPatient] | None = None,
                 reserve_resus: bool = True, n_resus: int = 2, n_general: int = 3,
                 n_doctors: int = 6):
        assert policy in POLICIES, policy
        self.policy, self.seed, self.horizon = policy, seed, hours * 60
        self.replan_every, self.ga_pop, self.ga_gen = replan_every, ga_pop, ga_generations
        self.reserve_resus = reserve_resus
        self.rng = np.random.default_rng(seed)
        # Resources (configurable for "what-if" capacity analysis)
        from optimization.problem import EXTRA_DOCTORS
        staff = default_doctors() + [Doctor(n, frozenset(sp)) for n, sp in EXTRA_DOCTORS]
        self.doctors: list[Doctor] = staff[:max(4, n_doctors)]  # >=4 keeps every specialty covered
        self.rooms: list[Room] = ([Room(f"Resus {k + 1}", "resus") for k in range(n_resus)]
                                  + [Room(f"ER Room {k + 1}", "general") for k in range(n_general)])
        self.doc_busy_until = [0.0] * len(self.doctors)
        self.room_busy_until = [0.0] * len(self.rooms)
        self.doc_busy_time = [0.0] * len(self.doctors)
        self.patients = patients if patients is not None else self._make_patients(load_scale)
        self.waiting: list[int] = []
        self.plan: list[tuple[int, int]] = []   # GA plan: (patient idx, doctor idx)
        self.last_plan_time = -1e9
        self.replans = 0
        self.ga_time = 0.0
        self.snapshots: list[dict] = []
        self.events: list[str] = []

    # ------------------------------------------------------------------
    def _make_patients(self, load_scale) -> list[SimPatient]:
        """Poisson arrival times + real dataset rows + ML triage."""
        from learning.predict import predict
        times = poisson_arrivals(self.rng, self.horizon, load_scale)
        df = pd.read_csv(DATASET_PATH)
        rows = df.sample(len(times), random_state=self.seed, replace=True).to_dict("records")
        preds = predict(pd.DataFrame(rows))
        out = []
        for k, (t, r, p) in enumerate(zip(times, rows, preds)):
            out.append(SimPatient(
                pid=f"S{k:04d}", arrival=float(t), pred=p["priority"], true=r["priority"],
                confidence=p["confidence"], specialty=required_specialty(r),
                service=sample_service_time(r["priority"], self.rng), features=r))
        return out

    def clone_patients(self) -> list[SimPatient]:
        """Fresh copies so several policies can replay the same day."""
        return [SimPatient(p.pid, p.arrival, p.pred, p.true, p.confidence, p.specialty,
                           p.service, p.features) for p in self.patients]

    # ------------------------------------------------------------------
    def _prio(self, i: int) -> str:
        p = self.patients[i]
        return p.true if self.policy == "Priority Queue (oracle)" else p.pred

    def _eligible_doctors(self, i, now):
        sp = self.patients[i].specialty
        return [d for d, doc in enumerate(self.doctors)
                if sp in doc.specialties and self.doc_busy_until[d] <= now + 1e-9]

    def _free_room(self, i, now):
        """Room rules (identical for every policy):
        * Critical patients need a resus room.
        * Others use a general room; they may borrow a resus room only if
          another resus room stays free ("resus reservation rule")."""
        free = [k for k in range(len(self.rooms)) if self.room_busy_until[k] <= now + 1e-9]
        resus = [k for k in free if self.rooms[k].kind == "resus"]
        general = [k for k in free if self.rooms[k].kind == "general"]
        if self._prio(i) == "Critical":
            return resus[0] if resus else None
        if general:
            return general[0]
        if self.reserve_resus and len(resus) >= 2:
            return resus[0]
        if not self.reserve_resus and resus:
            return resus[0]
        return None

    def _queue_order(self, now) -> list[tuple[int, int | None]]:
        """Waiting patients in the order the policy wants to serve them."""
        if self.policy == "FCFS":
            return [(i, None) for i in sorted(self.waiting, key=lambda i: self.patients[i].arrival)]
        if self.policy.startswith("Priority Queue"):
            heap = [(-PRIORITY_INDEX[self._prio(i)], self.patients[i].arrival, i) for i in self.waiting]
            heapq.heapify(heap)
            return [(heapq.heappop(heap)[2], None) for _ in range(len(heap))]
        # GA policy with a clinical SAFETY GUARD: critical patients are always
        # dispatched first (never traded off), then the GA plan, then any
        # newcomers not yet in the plan (PQ order).
        crit = sorted((i for i in self.waiting if self._prio(i) == "Critical"),
                      key=lambda i: self.patients[i].arrival)
        plan_doc = dict(self.plan)
        planned = [(i, d) for i, d in self.plan if i in self.waiting and i not in crit]
        in_plan = {i for i, _ in planned} | set(crit)
        rest = sorted((i for i in self.waiting if i not in in_plan),
                      key=lambda i: (-PRIORITY_INDEX[self._prio(i)], self.patients[i].arrival))
        return [(i, plan_doc.get(i)) for i in crit] + planned + [(i, None) for i in rest]

    def _replan(self, now):
        """Run the GA on the current waiting room (dynamic re-optimization)."""
        if len(self.waiting) < 2:
            self.plan = [(i, -1) for i in self.waiting]
            return
        pts = [Patient(self.patients[i].pid, self._prio(i), self.patients[i].specialty,
                       self.patients[i].arrival, self.patients[i].service) for i in self.waiting]
        docs = [Doctor(d.name, d.specialties, max(now, b)) for d, b in zip(self.doctors, self.doc_busy_until)]
        rooms = [Room(r.name, r.kind, max(now, b)) for r, b in zip(self.rooms, self.room_busy_until)]
        P = SchedulingProblem(pts, docs, rooms, now=now)
        t0 = time.perf_counter()
        res = genetic_algorithm(P, pop_size=self.ga_pop, generations=self.ga_gen,
                                seed_heuristic=True, seed=self.seed + self.replans)
        self.ga_time += time.perf_counter() - t0
        self.replans += 1
        sch = res.schedule
        order = np.argsort(sch.start, kind="stable")
        self.plan = [(self.waiting[j], int(sch.doctor[j])) for j in order]
        self.last_plan_time = now

    def _dispatch(self, now, push):
        """Start treatment for as many waiting patients as resources allow."""
        progress = True
        while progress and self.waiting:
            progress = False
            for i, planned_doc in self._queue_order(now):
                free_docs = self._eligible_doctors(i, now)
                k = self._free_room(i, now)
                if not free_docs or k is None:
                    continue
                if planned_doc is not None and planned_doc in free_docs:
                    d = planned_doc
                else:
                    d = free_docs[0]
                p = self.patients[i]
                p.start, p.end = now, now + p.service
                p.doctor, p.room = self.doctors[d].name, self.rooms[k].name
                self.doc_busy_until[d] = self.room_busy_until[k] = p.end
                self.doc_busy_time[d] += p.service
                self.waiting.remove(i)
                push(p.end, "finish", i)
                progress = True
                break

    # ------------------------------------------------------------------
    def run(self) -> "EDSimulation":
        ev: list = []
        seq = 0

        def push(t, kind, i):
            nonlocal seq
            seq += 1
            heapq.heappush(ev, (t, seq, kind, i))

        for i, p in enumerate(self.patients):
            push(p.arrival, "arrival", i)
        next_snap = 0.0
        while ev:
            now, _, kind, i = heapq.heappop(ev)
            while next_snap <= now and next_snap <= self.horizon:
                self._snapshot(next_snap)
                next_snap += 5.0
            if kind == "arrival":
                self.waiting.append(i)
                if self.policy == "GA re-optimization":
                    crit = self._prio(i) == "Critical"
                    if crit or now - self.last_plan_time >= self.replan_every:
                        if crit:
                            self.events.append(f"{now:7.1f} min: CRITICAL arrival {self.patients[i].pid}"
                                               f" -> queue re-optimized ({len(self.waiting)} waiting)")
                        self._replan(now)
            self._dispatch(now, push)
        return self

    def _snapshot(self, t):
        counts = {p: 0 for p in PRIORITIES}
        for i in self.waiting:
            counts[self._prio(i)] += 1
        busy = sum(b > t for b in self.doc_busy_until)
        self.snapshots.append({"time": t, "waiting": len(self.waiting), "busy_doctors": busy,
                               **{f"waiting_{p}": c for p, c in counts.items()}})

    # ------------------------------------------------------------------
    def log(self) -> pd.DataFrame:
        rows = []
        for p in self.patients:
            rows.append({"patient": p.pid, "arrival": p.arrival, "predicted": p.pred,
                         "true": p.true, "confidence": p.confidence, "specialty": p.specialty,
                         "service": p.service, "start": p.start, "end": p.end,
                         "wait": (p.start - p.arrival) if p.start is not None else np.nan,
                         "doctor": p.doctor, "room": p.room})
        return pd.DataFrame(rows)

    def kpis(self) -> dict:
        df = self.log()
        out = {"policy": self.policy, "seed": self.seed, "patients": len(df),
               "mean_wait": df["wait"].mean()}
        for p in PRIORITIES:
            m = df["true"] == p
            out[f"mean_wait_{p}"] = df.loc[m, "wait"].mean()
        crit = df["true"] == "Critical"
        high = df["true"] == "High"
        out["critical_within_5min_pct"] = 100 * (df.loc[crit, "wait"] <= CRITICAL_WAIT_THRESHOLD).mean()
        out["high_within_10min_pct"] = 100 * (df.loc[high, "wait"] <= MAX_WAIT["High"]).mean()
        out["p90_wait_Critical"] = df.loc[crit, "wait"].quantile(0.9)
        total = max(df["end"].max(), self.horizon)
        out["doctor_utilization_pct"] = 100 * sum(self.doc_busy_time) / (len(self.doctors) * total)
        out["replans"] = self.replans
        out["ga_time_s"] = self.ga_time
        return out

    def utilization_by_doctor(self) -> pd.DataFrame:
        total = max(self.log()["end"].max(), self.horizon)
        return pd.DataFrame({"doctor": [d.name for d in self.doctors],
                             "utilization_pct": [100 * b / total for b in self.doc_busy_time]})
