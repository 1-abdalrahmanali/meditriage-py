"""Synthetic emergency-department triage dataset generator.

WHY SYNTHETIC?
    Public triage datasets (e.g. the Korean KTAS dataset on Kaggle) need an
    account, licence terms and a manual download, and they are small, so we
    generate a *clinically grounded* dataset instead.  Every step is
    documented below and in ``data/DATASET.md`` so the examiners can see that
    the labels are not trivial.

HOW EACH PATIENT IS MADE (6 steps)
    1. Choose a clinical *archetype* (minor complaint, abdominal, infection,
       respiratory, cardiac, trauma, neurological) with realistic frequencies.
    2. Draw a hidden *acuity* a in [0, 1] from an archetype-specific Beta
       distribution (most ED patients are not very sick -> skewed to 0).
    3. Generate the TRUE physiology (vitals, pain, AVPU, symptoms) from the
       acuity with physiological noise.  Different archetypes deteriorate in
       different ways (shock vs. hypertension vs. hypoxia ...).
    4. Assign the triage label with ESI / Manchester-style rules applied to
       the TRUE values, plus a hidden comorbidity factor that the model never
       sees (e.g. immunosuppression, pregnancy, anticoagulants).
    5. Corrupt what the model observes: measurement noise on every vital,
       ~5% label noise between ADJACENT non-critical classes (inter-rater disagreement
       between triage nurses), and ~4-6% missing values (MCAR).
    6. Shuffle and save to CSV.

Because the model only sees noisy, partially missing measurements and not
the comorbidity factor, a perfect score is impossible - exactly as in a real
emergency department.

Run:  python -m data.generate_dataset
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from common.config import DATASET_PATH, PRIORITIES, SEED, SYMPTOMS

ARCHETYPES = {
    #   name          prob   beta(a, b)  for acuity
    "minor":        (0.28, (1.2, 6.0)),
    "abdominal":    (0.13, (1.6, 3.6)),
    "infection":    (0.15, (1.6, 3.2)),
    "respiratory":  (0.12, (1.8, 2.8)),
    "cardiac":      (0.12, (2.0, 2.6)),
    "trauma":       (0.13, (1.6, 2.8)),
    "neuro":        (0.07, (1.8, 2.6)),
}

# Probability that each archetype presents with each symptom.
SYMPTOM_PROFILE = {
    "minor":       {"headache": .25, "dizziness": .15, "vomiting": .10, "abdominal_pain": .10, "fever": .15},
    "abdominal":   {"abdominal_pain": .95, "vomiting": .55, "fever": .25, "bleeding": .08},
    "infection":   {"fever": .92, "vomiting": .30, "headache": .35, "shortness_of_breath": .20, "dizziness": .15},
    "respiratory": {"shortness_of_breath": .95, "fever": .40, "chest_pain": .20},
    "cardiac":     {"chest_pain": .88, "shortness_of_breath": .45, "dizziness": .30, "vomiting": .15},
    "trauma":      {"trauma": .97, "bleeding": .55, "dizziness": .15, "headache": .20},
    "neuro":       {"weakness_one_side": .70, "headache": .55, "dizziness": .45, "vomiting": .25},
}
BACKGROUND_SYMPTOM_P = 0.03  # random unrelated symptoms (noise)


def _avpu(score: float) -> int:
    """Convert a continuous consciousness score to AVPU (0=Alert .. 3=Unresponsive)."""
    if score < 0.76:
        return 0
    if score < 0.87:
        return 1
    if score < 0.95:
        return 2
    return 3


def _true_patient(rng: np.random.Generator) -> dict:
    """Steps 1-3: generate one patient's *true* clinical state."""
    names = list(ARCHETYPES)
    probs = np.array([ARCHETYPES[n][0] for n in names])
    arch = rng.choice(names, p=probs / probs.sum())
    a = rng.beta(*ARCHETYPES[arch][1])  # hidden acuity

    # ---- demographics ---------------------------------------------------
    if arch == "cardiac":
        age = rng.normal(62, 13)
    elif arch == "neuro":
        age = rng.normal(64, 15)
    elif arch == "trauma":
        age = rng.normal(35, 17)
    else:
        age = rng.normal(42, 21)
    age = int(np.clip(age, 1, 98))
    male = int(rng.random() < (0.62 if arch in ("trauma", "cardiac") else 0.48))

    # ---- symptoms --------------------------------------------------------
    sym = {s: int(rng.random() < BACKGROUND_SYMPTOM_P) for s in SYMPTOMS}
    for s, p in SYMPTOM_PROFILE[arch].items():
        if rng.random() < p:
            sym[s] = 1

    # ---- vitals (true physiology) -----------------------------------------
    temp = rng.normal(36.9, 0.35)
    if arch == "infection" or sym["fever"]:
        temp += 1.0 + 2.6 * a + rng.normal(0, 0.35)

    hr = 76 + 55 * a + rng.normal(0, 10) + 9 * max(temp - 37.2, 0)
    if arch == "cardiac" and rng.random() < 0.15:  # brady-arrhythmia
        hr = 70 - 45 * a + rng.normal(0, 6)

    sbp = rng.normal(126, 14) + 0.3 * (age - 45)
    shock_prone = arch in ("trauma", "infection", "cardiac", "abdominal")
    if shock_prone and rng.random() < 0.45:
        sbp -= 75 * a ** 2           # haemorrhagic / septic / cardiogenic shock
    elif arch in ("cardiac", "neuro") and rng.random() < 0.45:
        sbp += 80 * a                 # hypertensive emergency / stroke
    dbp = 0.6 * sbp + rng.normal(8, 6)

    if arch == "respiratory":
        spo2 = 98.5 - 18 * a ** 1.4
        rr = 16 + 20 * a
    elif arch in ("cardiac", "infection"):
        spo2 = 98.5 - 11 * a ** 2
        rr = 16 + 12 * a
    else:
        spo2 = 98.5 - 7 * a ** 3
        rr = 15 + 9 * a
    spo2 += rng.normal(0, 1.0)
    rr += rng.normal(0, 2.0)

    pain_base = {"trauma": 3, "abdominal": 3, "cardiac": 3}.get(arch, 1)
    pain = pain_base + 7 * a + rng.normal(0, 1.6)

    cons_score = a + rng.normal(0, 0.08) + (0.18 if arch == "neuro" else 0.0)
    consciousness = _avpu(cons_score)
    ambulance = int(rng.random() < 0.04 + 0.75 * a ** 1.5)

    return {
        "archetype": arch,
        "acuity": a,
        "age": age,
        "gender_male": male,
        "arrived_by_ambulance": ambulance,
        "heart_rate": float(np.clip(hr, 25, 220)),
        "systolic_bp": float(np.clip(sbp, 50, 250)),
        "diastolic_bp": float(np.clip(dbp, 25, 150)),
        "temperature": float(np.clip(temp, 33.5, 42.5)),
        "spo2": float(np.clip(spo2, 60, 100)),
        "resp_rate": float(np.clip(rr, 6, 50)),
        "pain_level": int(np.clip(round(pain), 0, 10)),
        "consciousness": consciousness,
        **sym,
    }


def triage_rule(p: dict) -> int:
    """Step 4: ESI / Manchester-inspired triage on TRUE values.

    Returns 0=Low, 1=Medium, 2=High, 3=Critical.
    """
    n_sym = sum(p[s] for s in SYMPTOMS)
    # Critical - immediate life threat (ESI 1)
    if (p["consciousness"] >= 2 or p["spo2"] < 88 or p["systolic_bp"] < 84
            or p["resp_rate"] >= 34 or p["heart_rate"] >= 150 or p["heart_rate"] < 40):
        return 3
    # High - high-risk situation / severe distress (ESI 2)
    if (p["consciousness"] == 1 or p["spo2"] < 91 or p["systolic_bp"] < 92
            or p["systolic_bp"] >= 200 or p["heart_rate"] >= 125 or p["resp_rate"] >= 27
            or p["temperature"] >= 40.0 or p["pain_level"] >= 8
            or (p["chest_pain"] and p["age"] >= 50)
            or p["weakness_one_side"]
            or (p["bleeding"] and p["heart_rate"] >= 110)):
        return 2
    # Medium - needs several resources, stable (ESI 3)
    if (p["pain_level"] >= 5 or p["temperature"] >= 38.5 or p["heart_rate"] >= 105
            or p["resp_rate"] >= 22 or p["spo2"] < 94 or p["systolic_bp"] >= 170
            or n_sym >= 3 or (p["age"] >= 70 and n_sym >= 1)
            or p["arrived_by_ambulance"]):
        return 1
    return 0  # Low (ESI 4-5)


def generate(n: int = 8000, seed: int = SEED) -> pd.DataFrame:
    """Generate ``n`` patients and return a DataFrame (steps 1-6)."""
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n):
        p = _true_patient(rng)
        label = triage_rule(p)

        # Hidden comorbidity: not visible to the model, raises urgency by one
        # level (capped at High - "Critical" is always defined by physiology).
        comorbid = rng.random() < 0.06 + 0.002 * p["age"]
        if comorbid and label < 2 and rng.random() < 0.45:
            label += 1

        # Measurement noise on what the triage nurse records.
        obs = dict(p)
        obs["heart_rate"] = round(p["heart_rate"] + rng.normal(0, 4))
        obs["systolic_bp"] = round(p["systolic_bp"] + rng.normal(0, 6))
        obs["diastolic_bp"] = round(p["diastolic_bp"] + rng.normal(0, 5))
        obs["temperature"] = round(p["temperature"] + rng.normal(0, 0.2), 1)
        obs["spo2"] = round(float(np.clip(p["spo2"] + rng.normal(0, 1.5), 50, 100)))
        obs["resp_rate"] = round(p["resp_rate"] + rng.normal(0, 2))
        obs["pain_level"] = int(np.clip(p["pain_level"] + rng.integers(-1, 2), 0, 10))

        # Label noise: triage nurses disagree by one level ~5% of the time.
        # Critical (ESI-1) is defined by objective physiology, so the noise is
        # applied only between Low / Medium / High.
        if label < 3 and rng.random() < 0.05:
            label = int(np.clip(label + rng.choice([-1, 1]), 0, 2))

        obs["priority"] = PRIORITIES[label]
        obs["hidden_comorbidity"] = int(comorbid)  # documentation only, NOT a feature
        rows.append(obs)

    df = pd.DataFrame(rows)

    # Missing values (MCAR) - typical in a busy ED.
    for col, frac in [("temperature", 0.06), ("diastolic_bp", 0.05),
                      ("resp_rate", 0.05), ("pain_level", 0.04), ("spo2", 0.02)]:
        mask = rng.random(len(df)) < frac
        df.loc[mask, col] = np.nan

    df.insert(0, "patient_id", [f"P{i:05d}" for i in range(len(df))])
    return df.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def main() -> None:
    df = generate()
    df.to_csv(DATASET_PATH, index=False)
    print(f"Saved {len(df)} patients -> {DATASET_PATH}")
    print(df["priority"].value_counts(normalize=True).round(3).to_string())
    print("Missing values per column:")
    print(df.isna().sum()[df.isna().sum() > 0].to_string())


if __name__ == "__main__":
    main()
