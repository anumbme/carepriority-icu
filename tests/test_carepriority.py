import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from carepriority import dashboard, data, evaluate, model, synthetic

ROOT = Path(__file__).resolve().parent.parent
MODEL = json.loads((ROOT / "model.json").read_text(encoding="utf-8"))
RESULTS = json.loads((ROOT / "results.json").read_text(encoding="utf-8"))


def events(*rows):
    return pd.DataFrame(rows, columns=["name", "hour", "value"])


def stays(**changes):
    row = {"patientunitstayid": 1, "uniquepid": "a", "hospitalid": 5, "age": "60", "unitvisitnumber": 1,
           "unitstaytype": "admit", "hospitaldischargeyear": 2014, "hospitaldischargestatus": "Alive",
           "unitdischargeoffset": 3000, "hospitaldischargeoffset": 9000, **changes}
    return pd.DataFrame([row])


def made_up_cohort(n=240, seed=0):
    rng = np.random.default_rng(seed)
    table = pd.DataFrame(rng.normal(size=(n, len(data.FEATURES))), columns=data.FEATURES)
    table["hospital"] = rng.integers(0, 30, n)
    table["signal"] = table["lactate_max"] + table["age"] + rng.normal(0, 0.5, n)
    table["died"] = (table["signal"] > 1).astype(int)
    return table


def test_nothing_after_24_hours_is_used():
    early = next(synthetic.patients())[3]
    late = events(("heart_rate", 24, 200), ("sbp", 30, 45), ("lactate", 25, 30), ("spo2", 24.01, 60))
    assert data.make_features(pd.concat([early, late]), 60) == data.make_features(early, 60)
    assert data.vital_sign_score(pd.concat([early, late])) == data.vital_sign_score(early)


def test_outcome_is_not_a_feature():
    words = ("died", "death", "expire", "discharge", "status", "hospital", "stay")
    assert not [f for f in data.FEATURES if any(w in f for w in words)]


def test_impossible_values_are_dropped_and_short_errors_smoothed():
    row = data.make_features(events(("sbp", 1, 110), ("sbp", 1.1, 50), ("sbp", 1.2, 112), ("sbp", 2, 0)), 50)
    assert row["sbp_min"] == 110


def test_missing_measurements_stay_missing():
    row = data.make_features(events(("heart_rate", 1, 80)), 50)
    assert np.isnan(row["lactate_max"]) and row["heart_rate_mean"] == 80
    result = model.score(MODEL, row)
    assert "Highest lactate" in result["missing"] and 0 < result["risk"] < 1


@pytest.mark.parametrize("vitals, expected", [
    ((80, 16, 98, 120, 37.0), 0), ((91, 21, 95, 110, 38.1), 6), ((131, 25, 91, 90, 35.0), 15), ((50, 11, 93, 100, 39.1), 8),
])
def test_vital_sign_score_uses_news2_bands(vitals, expected):
    names = ("heart_rate", "resp_rate", "spo2", "sbp", "temperature")
    assert data.vital_sign_score(events(*[(n, 23, v) for n, v in zip(names, vitals)])) == expected


@pytest.mark.parametrize("changes, kept", [
    ({}, 1), ({"age": "> 89"}, 1), ({"age": "17"}, 0), ({"unitdischargeoffset": 1000}, 0),
    ({"hospitaldischargestatus": "Expired", "hospitaldischargeoffset": 1400}, 0),
    ({"hospitaldischargestatus": None}, 0), ({"unitvisitnumber": 2}, 0),
])
def test_who_is_included(changes, kept):
    assert len(data.select_stays(stays(**changes))) == kept


def test_files_are_read_and_late_notes_ignored(tmp_path):
    stays().to_csv(tmp_path / "patient.csv.gz", index=False)
    note = ["patientunitstayid", "nursingchartoffset", "nursingchartentryoffset", "nursingchartcelltypevallabel",
            "nursingchartcelltypevalname", "nursingchartvalue"]
    pd.DataFrame([[1, 60, 65, "Heart Rate", "Heart Rate", "90"], [1, 120, 2000, "Heart Rate", "Heart Rate", "190"],
                  [1, 60, 65, "Temperature", "Temperature (C)", "37.5"]], columns=note).to_csv(tmp_path / "nurseCharting.csv.gz", index=False)
    pd.DataFrame([[1, 100, "BUN", 30.0], [1, 100, "glucose", 99.0]],
                 columns=["patientunitstayid", "labresultoffset", "labname", "labresult"]).to_csv(tmp_path / "lab.csv.gz", index=False)
    pd.DataFrame([[1, 180, 94, 18, 97, None]], columns=["patientunitstayid", "observationoffset", *data.MONITOR]).to_csv(tmp_path / "vitalPeriodic.csv.gz", index=False)
    pd.DataFrame([[1, 200, 105]], columns=["patientunitstayid", "observationoffset", *data.CUFF]).to_csv(tmp_path / "vitalAperiodic.csv.gz", index=False)
    row = data.load_cohort(tmp_path).iloc[0]
    assert (row["heart_rate_mean"], row["sbp_min"], row["urea_nitrogen_max"], row["temperature_mean"], row["died"]) == (92, 105, 30, 37.5, 0)


def test_hospitals_are_never_in_training_and_test():
    table = made_up_cohort()
    for train, test in evaluate.splits(table, 2):
        assert not set(table["hospital"].iloc[train]) & set(table["hospital"].iloc[test])


def test_evaluation_finds_a_real_signal_but_invents_none():
    table = made_up_cohort()
    parts, y = list(evaluate.splits(table, 2)), table["died"].to_numpy()
    assert evaluate.mean_auc(evaluate.predict(table, data.FEATURES, parts), parts, y) > 0.85
    rng, shuffled = np.random.default_rng(3), []
    for _ in range(20):
        wrong = rng.permutation(y)
        shuffled.append(evaluate.mean_auc(evaluate.predict(table, data.FEATURES, parts, wrong), parts, wrong))
    assert abs(np.mean(shuffled) - 0.5) < 0.06


def test_exported_model_gives_the_same_risk(tmp_path):
    table = made_up_cohort()
    table.loc[::7, "lactate_max"] = np.nan
    x = table[data.FEATURES].to_numpy(float)
    fitted = model.build_model().fit(x, table["died"])
    model.export(fitted, tmp_path / "m.json", 1, 1)
    saved = json.loads((tmp_path / "m.json").read_text(encoding="utf-8"))
    own = [model.score(saved, row)["risk"] for row in table[data.FEATURES].to_dict("records")]
    assert np.allclose(own, fitted.predict_proba(x)[:, 1])


def test_dashboard_is_current_and_shows_only_made_up_patients(tmp_path):
    queue = dashboard.build(MODEL, RESULTS, tmp_path / "index.html")
    page = (tmp_path / "index.html").read_text(encoding="utf-8")
    assert page == (ROOT / "docs" / "index.html").read_text(encoding="utf-8")
    assert all(re.fullmatch(r"Demo patient \d\d", p["name"]) for p in queue)
    assert [p["risk"] for p in queue] == sorted((p["risk"] for p in queue), reverse=True)
    assert "Demo with made-up patients" in page and "https://" not in page
