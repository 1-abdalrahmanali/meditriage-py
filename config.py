"""Global configuration and shared clinical rules for every MediTriage module.

Keeping paths, seeds, clinical constants, and rule helpers in one place makes
results reproducible and keeps all modules consistent with each other.
"""
from __future__ import annotations

from pathlib import Path
from typing import Mapping

# --------------------------------------------------------------------------
# Paths (root of the repository)
# --------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
DATASET_PATH = DATA_DIR / "triage_dataset.csv"
MODEL_DIR = ROOT / "learning" / "models"
MODEL_PATH = MODEL_DIR / "triage_model.pkl"
RESULTS_DIR = ROOT / "results"
FIG_DIR = RESULTS_DIR / "figures"
TABLE_DIR = RESULTS_DIR / "tables"

for _p in (DATA_DIR, MODEL_DIR, FIG_DIR, TABLE_DIR):
    _p.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------
# Reproducibility
# --------------------------------------------------------------------------
SEED = 42

# --------------------------------------------------------------------------
# Priority levels (index == ordinal severity, higher = more urgent)
# --------------------------------------------------------------------------
PRIORITIES = ["Low", "Medium", "High", "Critical"]
PRIORITY_INDEX = {p: i for i, p in enumerate(PRIORITIES)}

# Weight of one minute of waiting for each priority (used by the optimizer).
PRIORITY_WEIGHTS = {"Low": 1.0, "Medium": 2.0, "High": 5.0, "Critical": 10.0}

# Maximum acceptable waiting time (minutes) - Manchester Triage System style.
MAX_WAIT = {"Critical": 0.0, "High": 10.0, "Medium": 60.0, "Low": 120.0}
# Hard threshold for critical patients used in the optimizer penalty.
CRITICAL_WAIT_THRESHOLD = 5.0

PRIORITY_COLORS = {
    "Low": "#2E9D5B",
    "Medium": "#E3B505",
    "High": "#E8743B",
    "Critical": "#C8233C",
}

# --------------------------------------------------------------------------
# Features used by the classifier
# --------------------------------------------------------------------------
SYMPTOMS = [
    "chest_pain",
    "shortness_of_breath",
    "fever",
    "bleeding",
    "trauma",
    "abdominal_pain",
    "headache",
    "vomiting",
    "dizziness",
    "weakness_one_side",
]
VITALS = [
    "heart_rate",
    "systolic_bp",
    "diastolic_bp",
    "temperature",
    "spo2",
    "resp_rate",
]
CONSCIOUSNESS_LEVELS = ["Alert", "Verbal", "Pain", "Unresponsive"]  # AVPU scale

FEATURES = (
    ["age", "gender_male", "arrived_by_ambulance"]
    + VITALS
    + ["pain_level", "consciousness"]
    + SYMPTOMS
)

# --------------------------------------------------------------------------
# Medical specialties (shared by optimization / simulation / routing)
# --------------------------------------------------------------------------
SPECIALTIES = ["General", "Cardiology", "Trauma", "Neurology"]

# Which hospital department a specialty is routed to (search module).
SPECIALTY_TO_DEPARTMENT = {
    "General": "er_room",
    "Cardiology": "cardiology",
    "Trauma": "trauma_bay",
    "Neurology": "neurology",
}


# --------------------------------------------------------------------------
# Clinical helper functions (specialty routing & danger red flags)
# --------------------------------------------------------------------------
def required_specialty(patient: Mapping) -> str:
    """Map a patient's symptoms to the specialty that should treat them.

    The mapping is deliberately simple (rule based) - it is not the AI part
    of the project, it only gives the optimizer and router a realistic
    constraint ("a stroke patient needs a neurologist").
    """
    if patient.get("weakness_one_side", 0) or (
        patient.get("headache", 0) and patient.get("consciousness", 0) >= 1
    ):
        return "Neurology"
    if patient.get("trauma", 0) or patient.get("bleeding", 0):
        return "Trauma"
    if patient.get("chest_pain", 0):
        return "Cardiology"
    return "General"


def red_flags(patient: Mapping) -> list[str]:
    """Return human-readable danger signs found in the vitals (for the UI)."""
    flags = []

    def g(k, default=None):
        v = patient.get(k, default)
        try:
            return None if v is None or v != v else float(v)  # NaN check
        except (TypeError, ValueError):
            return None

    spo2, hr, sbp = g("spo2"), g("heart_rate"), g("systolic_bp")
    rr, temp, cons = g("resp_rate"), g("temperature"), g("consciousness", 0)
    pain = g("pain_level", 0)
    if spo2 is not None and spo2 < 90:
        flags.append(f"Low oxygen saturation (SpO2 {spo2:.0f}%)")
    if hr is not None and (hr > 130 or hr < 45):
        flags.append(f"Abnormal heart rate ({hr:.0f} bpm)")
    if sbp is not None and sbp < 90:
        flags.append(f"Hypotension (SBP {sbp:.0f} mmHg)")
    if sbp is not None and sbp > 190:
        flags.append(f"Severe hypertension (SBP {sbp:.0f} mmHg)")
    if rr is not None and (rr > 28 or rr < 9):
        flags.append(f"Abnormal respiratory rate ({rr:.0f}/min)")
    if temp is not None and (temp >= 39.5 or temp < 35):
        flags.append(f"Abnormal temperature ({temp:.1f} C)")
    if cons is not None and cons >= 1:
        flags.append("Reduced consciousness (AVPU below Alert)")
    if pain is not None and pain >= 8:
        flags.append(f"Severe pain ({pain:.0f}/10)")
    return flags
