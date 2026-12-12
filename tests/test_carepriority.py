import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from carepriority import dashboard, data, evaluate, model, monitor, synthetic

ROOT = Path(__file__).resolve().parent.parent
MODEL = json.loads((ROOT / "model.json").read_text(encoding="utf-8"))
MONITOR = json.loads((ROOT / "monitor.json").read_text(encoding="utf-8"))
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
    early = next(synthetic.patients())[2].query("hour < 24")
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


def test_exported_model_gives_the_same_risk():
    table = made_up_cohort()
    table.loc[::7, "lactate_max"] = np.nan
    x = table[data.FEATURES].to_numpy(float)
    fitted = model.build_model().fit(x, table["died"])
    saved = json.loads(json.dumps(model.fitted_numbers(fitted, 1, 1)))
    own = [model.score(saved, row)["risk"] for row in table[data.FEATURES].to_dict("records")]
    assert np.allclose(own, fitted.predict_proba(x)[:, 1])


def demo(number=0):
    _, story, events = list(synthetic.patients())[number]
    return story, events


@pytest.mark.parametrize("hour", [24, 30, 36])
def test_monitoring_never_uses_the_future(hour):
    story, events = demo(5)
    full = dashboard._hour(MONITOR, monitor.hourly_grid(events, 36), events[events["name"].isin(data.LABS)], story["age"], hour)
    known = events[events["hour"] < hour]
    cut = dashboard._hour(MONITOR, monitor.hourly_grid(known, 36), known[known["name"].isin(data.LABS)], story["age"], hour)
    assert full == cut


def test_values_typed_in_late_are_not_used():
    row = events(("heart_rate", 3.2, 80), ("heart_rate", 4.2, 150)).assign(known_hour=[3.4, 9.0])
    grid = monitor.hourly_grid(row, 12)
    assert grid[0, 3] == 80 and np.isnan(grid[0, 4])
    lab = events(("lactate", 5, 9.0)).assign(known_hour=[8.0])
    assert np.isnan(monitor.lab_features(lab, 7)["lactate_last"]) and monitor.lab_features(lab, 9)["lactate_last"] == 9


def test_old_vital_signs_count_as_missing():
    grid = np.full((len(data.VITALS), 12), np.nan)
    grid[0, 2] = 80
    assert monitor.vital_features(grid, 6)["heart_rate_now"] == 80
    assert np.isnan(monitor.vital_features(grid, 8)["heart_rate_now"])


@pytest.mark.parametrize("name, value, danger", [
    ("sbp", 89, True), ("sbp", 90, False), ("spo2", 89, True), ("heart_rate", 130, False), ("heart_rate", 131, True),
    ("heart_rate", 39, True), ("resp_rate", 31, True), ("resp_rate", 30, False), ("sbp", np.nan, False),
])
def test_danger_limits(name, value, danger):
    assert bool(monitor.is_danger(name, value)) == danger


def test_warnings_are_tested_only_where_they_are_news():
    base = {f"{n}_now": v for n, v in zip(monitor.DANGER, (80, 16, 97, 120))}
    table = pd.DataFrame([{**base, "measured": True, "in_danger_now": False}, {**base, "measured": True, "in_danger_now": True},
                          {**base, "measured": False, "in_danger_now": False}])
    assert len(monitor.warning_rows(table)) == 1


def test_forecast_range_is_ordered_and_grows():
    story, people = demo(5)
    row = monitor.features(monitor.hourly_grid(people, 36), people[people["name"].isin(data.LABS)], story["age"], 30)
    for name in data.VITALS:
        steps = monitor.predict_vital(MONITOR, name, row)
        assert len(steps) == monitor.AHEAD and all(low <= middle <= high for low, middle, high in steps)
        assert steps[-1][2] - steps[-1][0] > steps[0][2] - steps[0][0]


def test_dashboard_is_current_and_shows_only_made_up_patients(tmp_path):
    people = dashboard.build(MODEL, MONITOR, RESULTS, tmp_path / "index.html")
    page = (tmp_path / "index.html").read_text(encoding="utf-8")
    assert page == (ROOT / "docs" / "index.html").read_text(encoding="utf-8")
    assert all(re.fullmatch(r"Demo patient \d\d", p["name"]) for p in people)
    assert "Demo with made-up patients" in page and "https://" not in page


def test_readme_matches_the_results():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    stay, warning, forecast = RESULTS["stay"], RESULTS["warning"], RESULTS["forecast"]["sbp"]["6 h"]
    for number in (f"{stay['patients']:,}", f"{stay['auc_in_unseen_hospitals']['CarePriority model']['auc']:.2f}",
                   f"{warning['moments']:,}", f"{warning['levels']['low']['danger_followed']} of the {warning['new_danger_values']:,}",
                   str(forecast["average_error"]), str(forecast["average_error_if_unchanged"])):
        assert number in readme
