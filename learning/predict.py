"""Inference helpers: load the trained model, predict priority + confidence,
and explain *why* a prediction was made."""
from __future__ import annotations

from functools import lru_cache

import joblib
import numpy as np
import pandas as pd

from common.config import FEATURES, MODEL_PATH, PRIORITIES

# "Normal" reference values used for the counterfactual explanation.
NORMAL_REFERENCE = {
    "heart_rate": 78, "systolic_bp": 122, "diastolic_bp": 78, "temperature": 36.9,
    "spo2": 98, "resp_rate": 15, "pain_level": 1, "consciousness": 0,
    "arrived_by_ambulance": 0,
}
PRETTY = {
    "age": "Age", "gender_male": "Gender", "arrived_by_ambulance": "Arrived by ambulance",
    "heart_rate": "Heart rate", "systolic_bp": "Systolic BP", "diastolic_bp": "Diastolic BP",
    "temperature": "Temperature", "spo2": "SpO2", "resp_rate": "Respiratory rate",
    "pain_level": "Pain level", "consciousness": "Consciousness (AVPU)",
    "chest_pain": "Chest pain", "shortness_of_breath": "Shortness of breath", "fever": "Fever",
    "bleeding": "Bleeding", "trauma": "Trauma", "abdominal_pain": "Abdominal pain",
    "headache": "Headache", "vomiting": "Vomiting", "dizziness": "Dizziness",
    "weakness_one_side": "One-sided weakness",
}


def apply_critical_override(proba: np.ndarray, threshold: float) -> np.ndarray:
    """Argmax prediction, but force Critical when P(Critical) >= threshold."""
    pred = proba.argmax(axis=1)
    crit = PRIORITIES.index("Critical")
    pred[proba[:, crit] >= threshold] = crit
    return pred


@lru_cache(maxsize=1)
def load_model() -> dict:
    """Load (and cache) the saved model bundle."""
    if MODEL_PATH.exists():
        try:
            return joblib.load(MODEL_PATH)
        except Exception as exc:  # e.g. pickle from a different scikit-learn version
            print(f"Could not load {MODEL_PATH.name} ({exc}); retraining...")
    # Missing or incompatible model -> retrain (about 1 minute, fixed seed).
    from learning.train import main as train
    train()
    return joblib.load(MODEL_PATH)


def _to_frame(patients) -> pd.DataFrame:
    if isinstance(patients, dict):
        patients = [patients]
    df = pd.DataFrame(list(patients)) if not isinstance(patients, pd.DataFrame) else patients.copy()
    for f in FEATURES:
        if f not in df:
            df[f] = 0 if f not in NORMAL_REFERENCE else np.nan
    return df[FEATURES].astype(float)


def predict(patients) -> list[dict]:
    """Predict priority + confidence for one patient (dict) or many (DataFrame)."""
    b = load_model()
    X = _to_frame(patients)
    proba = b["pipeline"].predict_proba(X)
    pred = apply_critical_override(proba, b["critical_threshold"])
    out = []
    for i in range(len(X)):
        out.append({
            "priority": PRIORITIES[pred[i]],
            "confidence": float(proba[i, pred[i]]),
            "probabilities": {c: float(proba[i, j]) for j, c in enumerate(PRIORITIES)},
            "override": bool(pred[i] != proba[i].argmax()),
        })
    return out


def explain(patient: dict, top_k: int = 5) -> pd.DataFrame:
    """Local, model-agnostic explanation ("what-if normal" counterfactuals).

    For every abnormal feature we reset it to a normal value and measure how
    much the probability of the predicted class drops.  Big drop = this
    feature drove the decision.
    """
    b = load_model()
    X = _to_frame(patient)
    base = b["pipeline"].predict_proba(X)[0]
    cls = PRIORITIES.index(predict(patient)[0]["priority"])
    rows = []
    for f in FEATURES:
        if f in ("age", "gender_male"):
            ref = None
        elif f in NORMAL_REFERENCE:
            ref = NORMAL_REFERENCE[f]
        else:  # symptom flag
            ref = 0
        val = X.iloc[0][f]
        if ref is None or pd.isna(val) or val == ref:
            continue
        Xc = X.copy()
        Xc.iloc[0, Xc.columns.get_loc(f)] = ref
        p = b["pipeline"].predict_proba(Xc)[0]
        rows.append({"feature": PRETTY.get(f, f), "value": val, "normal_value": ref,
                     "impact": float(base[cls] - p[cls])})
    df = pd.DataFrame(rows, columns=["feature", "value", "normal_value", "impact"])
    return df.sort_values("impact", ascending=False).head(top_k).reset_index(drop=True)


def decision_path_rules(patient: dict) -> list[str]:
    """Human-readable IF-THEN rules followed by the Decision Tree."""
    b = load_model()
    dt = b["decision_tree"]
    X = dt.named_steps["impute"].transform(_to_frame(patient))
    tree = dt.named_steps["model"].tree_
    node_ids = dt.named_steps["model"].decision_path(X).indices
    rules = []
    for node in node_ids:
        if tree.children_left[node] == tree.children_right[node]:  # leaf
            continue
        f = FEATURES[tree.feature[node]]
        thr = tree.threshold[node]
        go_left = X[0, tree.feature[node]] <= thr
        rules.append(f"{PRETTY.get(f, f)} {'<=' if go_left else '>'} {thr:.1f}")
    return rules
