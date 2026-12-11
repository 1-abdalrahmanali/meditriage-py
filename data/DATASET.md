# MediTriage dataset – how it was made

**File:** `data/triage_dataset.csv` · **Generator:** `data/generate_dataset.py` (seed 42) · **Rows:** 8,000 patients

## Why synthetic?
Public triage datasets (e.g. the Korean KTAS emergency-triage dataset on Kaggle) require an account,
licence terms and manual download, and they are small (about 1,200 rows). Instead of using a toy dataset,
we generate a **clinically grounded** one and document every step, so the examiners can verify that the
labels are neither random nor trivially learnable.
If your team has the Kaggle file, you can replace the CSV as long as it has the same columns (see below).

## Generation process (6 steps)
| Step | What happens | Why |
|---|---|---|
| 1 | Pick an **archetype**: minor (28%), abdominal (13%), infection (15%), respiratory (12%), cardiac (12%), trauma (13%), neuro (7%) | Realistic case mix of an ED |
| 2 | Draw a hidden **acuity** `a ∈ [0,1]` from an archetype-specific Beta distribution | Most ED patients are not very sick (skewed to 0) |
| 3 | Generate the **true physiology** from `a`: vitals, pain, AVPU, symptoms (+3% random background symptoms) | Different archetypes deteriorate differently: shock (↓BP, ↑HR), hypoxia (↓SpO2, ↑RR), hypertension, fever… |
| 4 | Apply **ESI / Manchester-style rules** to the TRUE values → Low / Medium / High / Critical. A **hidden comorbidity** (6% + 0.2%/year of age) can raise Low→Medium or Medium→High | Labels follow real triage logic; the comorbidity is invisible to the model (irreducible error) |
| 5 | Corrupt what the model sees: **measurement noise** on every vital (HR ±4, SBP ±6, T ±0.2 °C, SpO2 ±1.5 …), **5% label noise** between adjacent non-critical classes (nurse disagreement), **MCAR missing values** (temperature 6%, diastolic 5%, RR 5%, pain 4%, SpO2 2%) | Real ED data is noisy and incomplete |
| 6 | Shuffle and save | – |

Critical (ESI-1) labels are never randomly flipped: in real triage they are defined by objective physiology
(unresponsive, SpO2 < 88%, SBP < 84, RR ≥ 34, HR ≥ 150 or < 40).

## Result
| Priority | Patients | Share |
|---|---|---|
| Low | 2,066 | 25.8% |
| Medium | 3,018 | 37.7% |
| High | 2,479 | 31.0% |
| Critical | 437 | **5.5%** (imbalanced, like reality) |

Missing values: temperature 469, diastolic BP 433, respiratory rate 409, pain 321, SpO2 156.

## Columns
* **Features (21):** `age, gender_male, arrived_by_ambulance, heart_rate, systolic_bp, diastolic_bp, temperature, spo2, resp_rate, pain_level, consciousness (0=Alert,1=Verbal,2=Pain,3=Unresponsive), chest_pain, shortness_of_breath, fever, bleeding, trauma, abdominal_pain, headache, vomiting, dizziness, weakness_one_side`
* **Target:** `priority`
* **Documentation-only columns (NOT used as features):** `patient_id, archetype, acuity, hidden_comorbidity`

Because of steps 4–5, the best model reaches ~80% accuracy, not an unrealistic 100%.
