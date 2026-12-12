"""Predict the next six hours from the hourly vital signs.

Two predictions are made at the same moment:
1. warning model: how likely is a NEW danger value in the next six hours?
2. forecast: where is each vital sign heading, and how uncertain is that?
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import roc_auc_score

from . import evaluate, model
from .data import LABS, PLAUSIBLE, VITALS, load_events, select_stays, vital_points

AHEAD = 6
LIMITS = (0.40, 0.20)        # high and medium warning, fixed before any testing
MOMENTS = range(24, 73, 6)  # hours after ICU admission at which a prediction is made
CARRY = 3                   # a vital sign older than this many hours counts as missing
# Fixed danger limits (lower, upper), chosen before any testing.
DANGER = {"heart_rate": (40, 130), "resp_rate": (8, 30), "spo2": (90, None), "sbp": (90, None)}

WARNING_FEATURES = (
    ["age"] + [f"{v}_{kind}" for v in VITALS for kind in ("now", "mean", "change")] + [f"{lab}_last" for lab in LABS]
)


def is_danger(name, values):
    low, high = DANGER[name]
    values = np.asarray(values, float)
    return (values < low) | (values > high if high is not None else False)


def hourly_grid(events, hours):
    """Median per hour; array [vital sign, hour] with NaN where nothing was measured."""
    grid = np.full((len(VITALS), hours), np.nan)
    e = events[events["name"].isin(VITALS) & (events["hour"] >= 0) & (events["hour"] < hours)]
    # Only values that were typed in during the same hour, so that nothing arrives late.
    e = e[np.floor(e["known_hour"]) <= np.floor(e["hour"])]
    limits = e["name"].map(PLAUSIBLE)
    e = e[(e["value"] >= limits.str[0]) & (e["value"] <= limits.str[1])]
    for (name, hour), value in e.groupby(["name", np.floor(e["hour"]).astype(int)])["value"].median().items():
        grid[VITALS.index(name), hour] = value
    return grid


def carry_forward(grid):
    return pd.DataFrame(grid.T).ffill(limit=CARRY).to_numpy().T


def vital_features(grid, moment):
    """Last value, mean and change of the six hours before `moment`."""
    past = carry_forward(grid[:, :moment])[:, -6:]
    row = {}
    for name, values in zip(VITALS, past):
        known = values[~np.isnan(values)]
        row[f"{name}_now"] = values[-1]
        row[f"{name}_mean"] = known.mean() if len(known) else np.nan
        row[f"{name}_change"] = values[-1] - values[0]
    return row


def lab_features(labs, moment):
    """Latest result of each blood test known before `moment`."""
    known = labs[(labs["hour"] < moment) & (labs["known_hour"] < moment)].sort_values("hour", kind="stable")
    last = known.groupby("name")["value"].last()
    return {f"{lab}_last": float(last.get(lab, np.nan)) for lab in LABS}


def features(grid, labs, age, moment):
    return {"age": float(age), **vital_features(grid, moment), **lab_features(labs, moment)}


def load_moments(folder):
    """One row per patient and prediction moment."""
    stays = select_stays(pd.read_csv(Path(folder) / "patient.csv.gz"))
    hours = max(MOMENTS) + AHEAD
    events = load_events(folder, set(stays["patientunitstayid"]), hours)
    by_stay = dict(tuple(events.groupby("patientunitstayid")))
    rows = []
    for stay in stays.itertuples():
        own = by_stay.get(stay.patientunitstayid)
        if own is None:
            continue
        grid, labs = hourly_grid(own, hours), own[own["name"].isin(LABS)]
        limits = labs["name"].map(PLAUSIBLE)
        labs = labs[(labs["value"] >= limits.str[0]) & (labs["value"] <= limits.str[1])]
        for moment in MOMENTS:
            if stay.unitdischargeoffset < moment * 60:
                break
            row = features(grid, labs, stay.age, moment)
            future = grid[:, moment:moment + AHEAD]
            alarm = [is_danger(n, future[VITALS.index(n)]) for n in DANGER]
            row.update({
                "patient": stay.uniquepid, "hospital": stay.hospitalid, "moment": moment,
                "measured": bool((~np.isnan(future[[VITALS.index(n) for n in DANGER]])).any()),
                "in_danger_now": any(bool(is_danger(n, row[f"{n}_now"])) for n in DANGER),
                "danger_next": int(np.any(alarm)),
            })
            row.update({f"{n}_plus_{h + 1}": future[i, h] for i, n in enumerate(VITALS) for h in range(AHEAD)})
            rows.append(row)
    return pd.DataFrame(rows)


def warning_rows(table):
    """Moments without a current danger value: here a warning would be new information."""
    known = table[[f"{n}_now" for n in DANGER]].notna().sum(axis=1) >= 3
    return table[table["measured"] & ~table["in_danger_now"] & known].reset_index(drop=True)


def forecast_inputs(name):
    return [f"{name}_now", f"{name}_mean", f"{name}_change"]


def forecast_rows(table, name, hour):
    return table.dropna(subset=[*forecast_inputs(name), f"{name}_plus_{hour}"])


def fit_forecast(rows, name, hour):
    """Predict the change from now, so that 'no change' is the natural starting point."""
    target = rows[f"{name}_plus_{hour}"] - rows[f"{name}_now"]
    return LinearRegression().fit(rows[forecast_inputs(name)].to_numpy(), target)


def check_warnings(table):
    rows = warning_rows(table).rename(columns={"danger_next": "died"})  # the shared test code calls the outcome "died"
    y, parts = rows["died"].to_numpy(), list(evaluate.splits(rows))
    simple = np.array([vital_points({v: r[f"{v}_now"] for v in VITALS}) for r in rows.to_dict("records")], float)
    scores = {"CarePriority warning": evaluate.predict(rows, WARNING_FEATURES, parts),
              "Simple vital-sign score": [simple[test] for _, test in parts]}
    drawn = {name: [] for name in scores}
    for weight in evaluate._hospital_weights(rows):
        for name, p in scores.items():
            drawn[name].append(evaluate.mean_auc(p, parts, y, weight))
    risk = np.zeros(len(y))
    for p, (_, test) in zip(scores["CarePriority warning"], parts):
        risk[test] += p / evaluate.REPEATS
    levels = np.array([model.level(r, LIMITS) for r in risk])
    gain = np.array(drawn["CarePriority warning"]) - np.array(drawn["Simple vital-sign score"])

    def interval(values):
        return [round(float(v), 3) for v in np.percentile(values, [2.5, 97.5])]

    return {
        "moments": len(rows), "patients": int(rows["patient"].nunique()), "hospitals": int(rows["hospital"].nunique()),
        "new_danger_values": int(y.sum()),
        "auc_in_unseen_hospitals": {n: {"auc": round(evaluate.mean_auc(p, parts, y), 3), "range": interval(drawn[n])} for n, p in scores.items()},
        "auc_gain_of_model": interval(gain),
        "levels": {k: {"moments": int((levels == k).sum()), "danger_followed": int(y[levels == k].sum()),
                       "average_predicted": round(float(risk[levels == k].mean()), 3)} for k in ("high", "medium", "low")},
    }


def check_forecasts(table):
    """Average error against 'everything stays as it is', and how often the 80 % range is right."""
    result = {}
    for name in VITALS:
        result[name] = {}
        for hour in (1, 3, 6):
            rows = forecast_rows(table, name, hour).rename(columns={"danger_next": "died"}).reset_index(drop=True)
            x, truth = rows[forecast_inputs(name)].to_numpy(), rows[f"{name}_plus_{hour}"].to_numpy()
            now, guess, inside = rows[f"{name}_now"].to_numpy(), np.zeros(len(rows)), np.zeros(len(rows), bool)
            for train, test in evaluate.splits(rows, 1):
                fitted = fit_forecast(rows.iloc[train], name, hour)
                low, high = np.percentile(truth[train] - now[train] - fitted.predict(x[train]), [10, 90])
                guess[test] = now[test] + fitted.predict(x[test])
                inside[test] = (truth[test] >= guess[test] + low) & (truth[test] <= guess[test] + high)
            result[name][f"{hour} h"] = {
                "cases": len(rows), "average_error": round(float(np.abs(truth - guess).mean()), 2),
                "average_error_if_unchanged": round(float(np.abs(truth - now).mean()), 2), "inside_80_percent_range": round(float(inside.mean()), 3)}
    return result


def train(table):
    """Final models on all data, as plain numbers."""
    rows = warning_rows(table)
    fitted = model.build_model().fit(rows[WARNING_FEATURES].to_numpy(float), rows["danger_next"])
    forecast = {}
    for name in VITALS:
        forecast[name] = []
        for hour in range(1, AHEAD + 1):
            part = forecast_rows(table, name, hour)
            line = fit_forecast(part, name, hour)
            error = part[f"{name}_plus_{hour}"] - part[f"{name}_now"] - line.predict(part[forecast_inputs(name)].to_numpy())
            forecast[name].append({"intercept": float(line.intercept_), "weight": line.coef_.tolist(),
                                   "range": np.percentile(error, [10, 90]).tolist()})
    return {"warning": model.fitted_numbers(fitted, rows["patient"].nunique(), rows["hospital"].nunique(), WARNING_FEATURES), "forecast": forecast}


def predict_vital(trained, name, row):
    """Expected value with its 80 % range for each of the next hours."""
    x = np.array([row[f] for f in forecast_inputs(name)])
    result = []
    for step in trained["forecast"][name]:
        middle = x[0] + step["intercept"] + float(np.dot(step["weight"], x))
        result.append([middle + step["range"][0], middle, middle + step["range"][1]])
    return np.clip(result, *PLAUSIBLE[name]).round(1).tolist()
