"""Read the open eICU demo and build one row per intensive care patient.

Only information from the first 24 hours is used. The outcome is kept apart
from the inputs and is never passed to the feature code.
"""
from pathlib import Path

import numpy as np
import pandas as pd

WINDOW_HOURS = 24
LAB_LOOKBACK_HOURS = 6  # blood tests taken shortly before ICU admission also count

# Nurse charting: (label, value name) -> our name
CHARTED = {
    ("Heart Rate", "Heart Rate"): "heart_rate",
    ("Respiratory Rate", "Respiratory Rate"): "resp_rate",
    ("O2 Saturation", "O2 Saturation"): "spo2",
    ("Non-Invasive BP", "Non-Invasive BP Systolic"): "sbp",
    ("Invasive BP", "Invasive BP Systolic"): "sbp",
    ("Temperature", "Temperature (C)"): "temperature",
}
MONITOR = {"heartrate": "heart_rate", "respiration": "resp_rate", "sao2": "spo2", "systemicsystolic": "sbp"}
CUFF = {"noninvasivesystolic": "sbp"}
LAB_NAMES = {
    "lactate": "lactate", "creatinine": "creatinine", "BUN": "urea_nitrogen",
    "WBC x 1000": "white_cells", "platelets x 1000": "platelets",
    "bicarbonate": "bicarbonate", "HCO3": "bicarbonate",
}
VITALS = ["heart_rate", "resp_rate", "spo2", "sbp", "temperature"]
LABS = sorted(set(LAB_NAMES.values()))
# Values outside these limits are treated as recording errors.
PLAUSIBLE = {
    "heart_rate": (20, 250), "resp_rate": (3, 70), "spo2": (50, 100),
    "sbp": (40, 260), "temperature": (28, 43), "lactate": (0.1, 35),
    "creatinine": (0.1, 25), "urea_nitrogen": (1, 250), "white_cells": (0.1, 300),
    "platelets": (2, 1500), "bicarbonate": (3, 60),
}

FEATURES = [
    "age", "heart_rate_mean", "heart_rate_change", "resp_rate_mean", "spo2_mean",
    "sbp_min", "sbp_change", "temperature_mean", "lactate_max", "creatinine_max",
    "urea_nitrogen_max", "white_cells_max", "platelets_min", "bicarbonate_min",
]


def in_window(events):
    """Keep plausible values from the allowed time window only.

    `events` has the columns name, hour (hours since ICU admission) and value.
    Vital signs become one median per hour, so that a short sensor error or a
    monitor that records every five minutes does not dominate.
    """
    low = events["name"].map(lambda n: PLAUSIBLE[n][0])
    high = events["name"].map(lambda n: PLAUSIBLE[n][1])
    start = np.where(events["name"].isin(LABS), -LAB_LOOKBACK_HOURS, 0)
    keep = (
        (events["hour"] >= start) & (events["hour"] < WINDOW_HOURS)
        & (events["value"] >= low) & (events["value"] <= high)
    )
    events = events.loc[keep, ["name", "hour", "value"]]
    vital = events["name"].isin(VITALS)
    hourly = events[vital].assign(hour=np.floor(events.loc[vital, "hour"]))
    hourly = hourly.groupby(["name", "hour"], as_index=False)["value"].median()
    return pd.concat([hourly, events[~vital]]).sort_values("hour", kind="stable")


def make_features(events, age):
    """Turn the first 24 hours of one stay into a dictionary of features."""
    events = in_window(events)
    series = {name: group for name, group in events.groupby("name")}

    def stat(name, how):
        return float(getattr(series[name]["value"], how)()) if name in series else np.nan

    def change(name):
        """Mean of the last 6 hours minus the mean of the first 6 hours."""
        if name not in series:
            return np.nan
        s = series[name]
        early = s.loc[s["hour"] < 6, "value"]
        late = s.loc[s["hour"] >= WINDOW_HOURS - 6, "value"]
        return float(late.mean() - early.mean()) if len(early) and len(late) else np.nan

    row = {"age": float(age)}
    for name in ("heart_rate", "resp_rate", "spo2", "temperature"):
        row[f"{name}_mean"] = stat(name, "mean")
    row["heart_rate_change"] = change("heart_rate")
    row["sbp_min"] = stat("sbp", "min")
    row["sbp_change"] = change("sbp")
    for name in ("lactate", "creatinine", "urea_nitrogen", "white_cells"):
        row[f"{name}_max"] = stat(name, "max")
    for name in ("platelets", "bicarbonate"):
        row[f"{name}_min"] = stat(name, "min")
    return {name: row[name] for name in FEATURES}


_TOP = float("inf")
# Published NEWS2 bands: (upper limit, points)
NEWS2_BANDS = {
    "resp_rate": [(8, 3), (11, 1), (20, 0), (24, 2), (_TOP, 3)],
    "spo2": [(91, 3), (93, 2), (95, 1), (_TOP, 0)],
    "sbp": [(90, 3), (100, 2), (110, 1), (219, 0), (_TOP, 3)],
    "heart_rate": [(40, 3), (50, 1), (90, 0), (110, 1), (130, 2), (_TOP, 3)],
    "temperature": [(35.0, 3), (36.0, 1), (38.0, 0), (39.0, 1), (_TOP, 2)],
}


def vital_points(values):
    """Simplified early warning score from a dictionary of current vital signs.

    Oxygen therapy and consciousness are left out, so this is NOT a full NEWS2 score.
    """
    total = 0
    for name, bands in NEWS2_BANDS.items():
        value = values.get(name)
        if value is None or np.isnan(value):
            continue
        # Rounded to the precision on which the bands are defined.
        value = round(value, 1 if name == "temperature" else 0)
        total += next(points for upper, points in bands if value <= upper)
    return total


def vital_sign_score(events):
    """The same score for the last vital signs in the 24-hour window."""
    return vital_points(in_window(events).groupby("name")["value"].last().to_dict())

def select_stays(patient):
    """One first ICU admission per patient: adults still in the ICU after 24 hours."""
    p = patient.copy()
    p["age"] = pd.to_numeric(p["age"].replace("> 89", "90"), errors="coerce")
    limit = WINDOW_HOURS * 60
    keep = (
        (p["unitvisitnumber"] == 1) & (p["unitstaytype"] == "admit") & (p["age"] >= 18)
        & p["hospitaldischargestatus"].isin(["Alive", "Expired"])
        & (p["unitdischargeoffset"] >= limit) & (p["hospitaldischargeoffset"] > limit)
    )
    p = p[keep].sort_values(["hospitaldischargeyear", "patientunitstayid"])
    return p.groupby("uniquepid", as_index=False).first()


def _long(table, columns):
    """Wide monitor table -> one measurement per row."""
    table = table.rename(columns={**columns, "observationoffset": "minute"})
    parts = [table[["patientunitstayid", "minute", c]].rename(columns={c: "value"}).assign(name=c)
             for c in dict.fromkeys(columns.values())]
    return pd.concat(parts)


def load_events(folder, stay_ids, hours=WINDOW_HOURS):
    """Vital signs and blood tests of the chosen stays, with hours since ICU admission."""
    folder, limit = Path(folder), hours * 60

    def read(name, time, columns):
        table = pd.read_csv(folder / f"{name}.csv.gz", usecols=["patientunitstayid", time, *columns], low_memory=False)
        return table[table["patientunitstayid"].isin(stay_ids) & (table[time] < limit)]

    notes = read("nurseCharting", "nursingchartoffset", [
        "nursingchartentryoffset", "nursingchartcelltypevallabel", "nursingchartcelltypevalname", "nursingchartvalue"])
    notes = notes[notes["nursingchartentryoffset"] < limit]  # it must also have been typed in by then
    pairs = zip(notes["nursingchartcelltypevallabel"], notes["nursingchartcelltypevalname"])
    notes = notes.assign(name=[CHARTED.get(p) for p in pairs],
                         value=pd.to_numeric(notes["nursingchartvalue"], errors="coerce"),
                         minute=notes["nursingchartoffset"],
                         entered=notes["nursingchartentryoffset"])
    labs = read("lab", "labresultoffset", ["labname", "labresult"])
    labs = labs.assign(name=labs["labname"].map(LAB_NAMES), value=labs["labresult"], minute=labs["labresultoffset"])

    columns = ["patientunitstayid", "name", "minute", "value"]
    events = pd.concat([
        notes[[*columns, "entered"]], labs[columns],
        _long(read("vitalPeriodic", "observationoffset", list(MONITOR)), MONITOR)[columns],
        _long(read("vitalAperiodic", "observationoffset", list(CUFF)), CUFF)[columns],
    ]).dropna(subset=["name", "value"])
    events["hour"] = events["minute"] / 60
    # When a value became known: nurses sometimes type in a value hours later.
    events["known_hour"] = events["entered"].fillna(events["minute"]) / 60
    return events


def load_cohort(folder):
    """Return a table with features, the comparison score, hospital and outcome."""
    stays = select_stays(pd.read_csv(Path(folder) / "patient.csv.gz"))
    events = load_events(folder, set(stays["patientunitstayid"]))
    by_stay = dict(tuple(events.groupby("patientunitstayid")[["name", "hour", "value"]]))
    rows = []
    for stay in stays.itertuples():
        own = by_stay.get(stay.patientunitstayid)
        if own is None or "heart_rate" not in set(in_window(own)["name"]):
            continue
        rows.append({
            **make_features(own, stay.age),
            "vital_sign_score": vital_sign_score(own),
            "hospital": stay.hospitalid,
            "died": int(stay.hospitaldischargestatus == "Expired"),
            "hours_after_prediction": stay.hospitaldischargeoffset / 60 - WINDOW_HOURS,
        })
    return pd.DataFrame(rows)
