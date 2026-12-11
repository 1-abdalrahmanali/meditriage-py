"""Tests for the dataset, the trained model and the simulation."""
import numpy as np
import pandas as pd
import pytest

from common.config import FEATURES, PRIORITIES
from data.generate_dataset import generate, triage_rule
from simulation.ed_simulation import EDSimulation, arrival_rate, poisson_arrivals


def test_generator_reproducible_and_noisy():
    a, b = generate(500, seed=1), generate(500, seed=1)
    pd.testing.assert_frame_equal(a, b)
    assert set(a["priority"]) == set(PRIORITIES)
    assert a[FEATURES].isna().any().any(), "dataset should contain missing values"


def test_triage_rule_extremes():
    base = dict(age=30, arrived_by_ambulance=0, heart_rate=80, systolic_bp=120, temperature=36.9,
                spo2=98, resp_rate=15, pain_level=1, consciousness=0, chest_pain=0,
                shortness_of_breath=0, fever=0, bleeding=0, trauma=0, abdominal_pain=0,
                headache=0, vomiting=0, dizziness=0, weakness_one_side=0)
    assert triage_rule(base) == 0
    assert triage_rule(dict(base, spo2=80)) == 3
    assert triage_rule(dict(base, consciousness=3)) == 3
    assert triage_rule(dict(base, chest_pain=1, age=60)) == 2
    assert triage_rule(dict(base, pain_level=6)) == 1


def test_model_predictions_and_override():
    from learning.predict import explain, load_model, predict
    b = load_model()
    assert 0 < b["critical_threshold"] < 1
    assert b["test_metrics"]["critical_recall"] >= 0.85
    crit = dict(age=70, heart_rate=150, systolic_bp=70, spo2=82, resp_rate=36, consciousness=2,
                temperature=37, diastolic_bp=40, pain_level=5)
    calm = dict(age=25, heart_rate=78, systolic_bp=120, spo2=99, resp_rate=14, consciousness=0,
                temperature=36.8, diastolic_bp=78, pain_level=1)
    p = predict([crit, calm])
    assert p[0]["priority"] == "Critical"
    assert p[1]["priority"] == "Low"
    assert abs(sum(p[0]["probabilities"].values()) - 1) < 1e-6
    ex = explain(crit)
    assert len(ex) > 0 and ex["impact"].iloc[0] > 0


def test_poisson_process_rate():
    rng = np.random.default_rng(0)
    counts = [len(poisson_arrivals(rng, 24 * 60)) for _ in range(30)]
    expected = sum(arrival_rate(m) for m in range(0, 24 * 60)) / 60
    assert abs(np.mean(counts) - expected) < 0.1 * expected


@pytest.mark.parametrize("policy", ["FCFS", "Priority Queue", "GA re-optimization"])
def test_simulation_serves_everyone_consistently(policy):
    base = EDSimulation(seed=5, hours=4, load_scale=3.0)  # busy enough to need re-planning
    sim = EDSimulation(policy=policy, seed=5, hours=4, patients=base.clone_patients()).run()
    log = sim.log()
    assert log["start"].notna().all(), "every patient must eventually be treated"
    assert (log["start"] >= log["arrival"] - 1e-9).all()
    for col in ("doctor", "room"):
        for _, g in log.groupby(col):
            g = g.sort_values("start")
            assert (g["start"].values[1:] >= g["end"].values[:-1] - 1e-9).all()
    k = sim.kpis()
    assert 0 <= k["doctor_utilization_pct"] <= 100
    if policy == "GA re-optimization":
        assert k["replans"] > 0
