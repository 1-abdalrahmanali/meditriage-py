"""The patient -> doctor/room scheduling problem.

Decision variables (a candidate solution)
    * ``order``  - a permutation of the waiting patients (who is served first)
    * ``doctors`` - for every patient, which ELIGIBLE doctor treats them

Decoder ("schedule builder")
    Patients are placed one by one in ``order``.  A patient starts at
        max(arrival time, now, doctor free time, room free time)
    in the compatible room that frees up first.  Because doctors are only
    ever chosen from the eligible list and a room holds one patient at a
    time, every decoded schedule satisfies the HARD constraints
    (specialty match, room capacity, resus rooms for critical patients with
    one resus room always reserved for them) by construction.

Objective (minimise)
    sum_p  w(priority_p) * wait_p                              (weighted waiting)
  + CRITICAL_PENALTY * sum_{critical p} max(0, wait_p - 5 min)  (hard-ish limit)
  + HIGH_PENALTY     * sum_{high p}     max(0, wait_p - 10 min) (soft limit)
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from common.config import (
    CRITICAL_WAIT_THRESHOLD,
    MAX_WAIT,
    PRIORITIES,
    PRIORITY_INDEX,
    PRIORITY_WEIGHTS,
    SEED,
)

CRITICAL_PENALTY = 1000.0
HIGH_PENALTY = 20.0


@dataclass
class Patient:
    pid: str
    priority: str
    specialty: str
    arrival: float          # minutes (negative = already waiting before "now")
    service: float          # treatment duration in minutes

    @property
    def weight(self) -> float:
        return PRIORITY_WEIGHTS[self.priority]


@dataclass
class Doctor:
    name: str
    specialties: frozenset
    available_from: float = 0.0


@dataclass
class Room:
    name: str
    kind: str               # "resus" or "general"
    available_from: float = 0.0


@dataclass
class Schedule:
    start: np.ndarray       # start time per patient
    doctor: np.ndarray      # doctor index per patient
    room: np.ndarray        # room index per patient
    cost: float = 0.0
    details: dict = field(default_factory=dict)


DEFAULT_DOCTORS = [
    ("Dr. Hassan (Emergency)", {"General", "Trauma"}),
    ("Dr. Mona (Cardiology)", {"General", "Cardiology"}),
    ("Dr. Karim (Emergency)", {"General"}),
    ("Dr. Salma (Neurology)", {"General", "Neurology"}),
    ("Dr. Youssef (Surgery)", {"Trauma", "General"}),
    ("Dr. Nour (Internal Med.)", {"Cardiology", "Neurology", "General"}),
]
# Extra staff used only by the simulation's "what-if" capacity analysis.
EXTRA_DOCTORS = [
    ("Dr. Omar (Emergency)", {"General", "Trauma"}),
    ("Dr. Laila (Cardiology)", {"General", "Cardiology"}),
]
DEFAULT_ROOMS = [("Resus 1", "resus"), ("Resus 2", "resus"),
                 ("ER Room 1", "general"), ("ER Room 2", "general"), ("ER Room 3", "general")]

SERVICE_MEAN = {"Critical": 40.0, "High": 28.0, "Medium": 18.0, "Low": 10.0}


def default_doctors(available=None) -> list[Doctor]:
    available = available or [0.0] * len(DEFAULT_DOCTORS)
    return [Doctor(n, frozenset(s), a) for (n, s), a in zip(DEFAULT_DOCTORS, available)]


def default_rooms(available=None) -> list[Room]:
    available = available or [0.0] * len(DEFAULT_ROOMS)
    return [Room(n, k, a) for (n, k), a in zip(DEFAULT_ROOMS, available)]


def sample_service_time(priority: str, rng: np.random.Generator) -> float:
    """Log-normal treatment time with the priority-specific mean."""
    mean, sigma = SERVICE_MEAN[priority], 0.35
    mu = np.log(mean) - sigma ** 2 / 2
    return float(np.clip(rng.lognormal(mu, sigma), 3, 180))


class SchedulingProblem:
    """Holds the data, the decoder and the objective function."""

    def __init__(self, patients: list[Patient], doctors: list[Doctor], rooms: list[Room],
                 now: float = 0.0):
        self.patients, self.doctors, self.rooms, self.now = patients, doctors, rooms, now
        self.n = len(patients)
        self.arrival = np.array([p.arrival for p in patients], float)
        self.service = np.array([p.service for p in patients], float)
        self.weight = np.array([p.weight for p in patients], float)
        self.prio = np.array([PRIORITY_INDEX[p.priority] for p in patients])
        # Eligible doctors (hard constraint: specialty)
        self.eligible = []
        for p in patients:
            el = [j for j, d in enumerate(doctors) if p.specialty in d.specialties]
            if not el:
                raise ValueError(f"No doctor can treat specialty {p.specialty}")
            self.eligible.append(el)
        # Compatible rooms (hard constraints):
        #   * critical patients need a resus room;
        #   * the LAST resus room is reserved for critical patients, so
        #     non-critical patients may only borrow the other resus rooms
        #     (same "keep one resus free" policy as the simulation).
        resus = [k for k, r in enumerate(rooms) if r.kind == "resus"]
        general = [k for k, r in enumerate(rooms) if r.kind == "general"]
        borrowable = resus[:-1] if len(resus) >= 2 else []
        self.rooms_for = [resus if p.priority == "Critical" else (general + borrowable or resus)
                          for p in patients]
        self.evaluations = 0

    # ------------------------------------------------------------------
    def decode(self, order, doctor_genes=None) -> Schedule:
        """Build a feasible schedule from a permutation (+ optional doctors)."""
        self.evaluations += 1
        d_free = [d.available_from for d in self.doctors]
        r_free = [r.available_from for r in self.rooms]
        start = np.zeros(self.n)
        doc = np.zeros(self.n, int)
        room = np.zeros(self.n, int)
        now = self.now
        for i in order:
            ready = max(self.arrival[i], now)
            rooms = self.rooms_for[i]
            # earliest free compatible room (ties -> first listed, general first)
            k = min(rooms, key=lambda r: r_free[r])
            if doctor_genes is None:      # greedy: doctor who can start earliest
                j = min(self.eligible[i], key=lambda d: d_free[d])
            else:
                j = int(doctor_genes[i])
            s = max(ready, d_free[j], r_free[k])
            start[i], doc[i], room[i] = s, j, k
            d_free[j] = r_free[k] = s + self.service[i]
        sch = Schedule(start, doc, room)
        sch.cost = self.objective(sch)
        return sch

    def waits(self, sch: Schedule) -> np.ndarray:
        """Waiting time of every patient (start is never before arrival)."""
        return sch.start - self.arrival

    def objective(self, sch: Schedule) -> float:
        w = sch.start - self.arrival
        cost = float(np.dot(self.weight, w))
        crit = self.prio == PRIORITY_INDEX["Critical"]
        high = self.prio == PRIORITY_INDEX["High"]
        cost += CRITICAL_PENALTY * float(np.maximum(0, w[crit] - CRITICAL_WAIT_THRESHOLD).sum())
        cost += HIGH_PENALTY * float(np.maximum(0, w[high] - MAX_WAIT["High"]).sum())
        return cost

    def fitness(self, order, doctor_genes) -> float:
        return self.decode(order, doctor_genes).cost

    # ------------------------------------------------------------------
    def summary(self, sch: Schedule) -> dict:
        """Readable KPIs of a schedule."""
        w = sch.start - self.arrival
        out = {"objective": sch.cost, "mean_wait": float(w.mean()),
               "weighted_mean_wait": float(np.dot(self.weight, w) / self.weight.sum())}
        for k, p in enumerate(PRIORITIES):
            m = self.prio == k
            out[f"mean_wait_{p}"] = float(w[m].mean()) if m.any() else 0.0
        crit = self.prio == PRIORITY_INDEX["Critical"]
        out["max_wait_Critical"] = float(w[crit].max()) if crit.any() else 0.0
        out["critical_violations"] = int((w[crit] > CRITICAL_WAIT_THRESHOLD).sum())
        out["high_violations"] = int((w[self.prio == 2] > MAX_WAIT["High"]).sum())
        out["makespan"] = float((sch.start + self.service).max() - self.now)
        return out

    def to_frame(self, sch: Schedule) -> pd.DataFrame:
        rows = []
        for i, p in enumerate(self.patients):
            rows.append({"patient": p.pid, "priority": p.priority, "specialty": p.specialty,
                         "arrival": p.arrival, "start": sch.start[i],
                         "end": sch.start[i] + p.service, "wait": sch.start[i] - p.arrival,
                         "doctor": self.doctors[sch.doctor[i]].name,
                         "room": self.rooms[sch.room[i]].name})
        return pd.DataFrame(rows).sort_values("start").reset_index(drop=True)


# How long ago (max, minutes) a patient of each priority can have arrived and
# still be waiting at "now" - critical patients are never left in the backlog.
BACKLOG_AGE = {"Critical": 2.0, "High": 10.0, "Medium": 50.0, "Low": 90.0}


def make_scenario(n_waiting: int = 18, n_incoming: int = 12, seed: int = SEED) -> SchedulingProblem:
    """A busy ED snapshot built from REAL rows of our triage dataset.

    * ``n_waiting`` patients already waiting (urgent ones arrived recently)
    * ``n_incoming`` pre-announced arrivals in the next 60 min (ambulances)
    * backlog arrival times depend on priority (see ``BACKLOG_AGE``)
    * doctors / rooms become free at random times in the next 15 min
    """
    from common.clinical import required_specialty
    from common.config import DATASET_PATH

    rng = np.random.default_rng(seed)
    df = pd.read_csv(DATASET_PATH)
    # Over-sample urgent cases a little: a crowded evening shift.
    w = df["priority"].map({"Low": 1, "Medium": 1, "High": 1.3, "Critical": 2.0}).to_numpy()
    rows = df.sample(n_waiting + n_incoming, weights=w, random_state=seed).to_dict("records")
    patients = []
    for i, r in enumerate(rows):
        if i < n_waiting:   # already in the waiting room - urgent ones arrived recently
            arrival = -rng.uniform(0, BACKLOG_AGE[r["priority"]])
        else:               # pre-announced arrivals during the next hour
            arrival = rng.uniform(0, 60)
        patients.append(Patient(r["patient_id"], r["priority"], required_specialty(r),
                                round(arrival, 1), round(sample_service_time(r["priority"], rng), 1)))
    doctors = default_doctors(list(np.round(rng.uniform(0, 15, len(DEFAULT_DOCTORS)), 1)))
    rooms = default_rooms(list(np.round(rng.uniform(0, 15, len(DEFAULT_ROOMS)), 1)))
    return SchedulingProblem(patients, doctors, rooms, now=0.0)
