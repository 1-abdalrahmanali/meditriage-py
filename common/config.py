"""Global configuration shared by every MediTriage module.

Keeping paths, seeds and clinical constants in one place makes results
reproducible and keeps the modules consistent with each other.
"""
from __future__ import annotations

from pathlib import Path

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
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
