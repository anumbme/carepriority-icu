"""Logistic regression that can explain each score."""
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import FEATURES, VITALS

# Chosen before any testing on this dataset and not tuned afterwards.
REGULARISATION = 0.1
HIGH, MEDIUM = 0.25, 0.10  # fixed limits: a level may be empty if nobody reaches it

LABELS = {
    "age": ("Age", "years"),
    "heart_rate_mean": ("Average heart rate", "/min"),
    "heart_rate_change": ("Heart rate change over 24 h", "/min"),
    "resp_rate_mean": ("Average breathing rate", "/min"),
    "spo2_mean": ("Average oxygen saturation", "%"),
    "sbp_min": ("Lowest systolic blood pressure", "mmHg"),
    "sbp_change": ("Blood pressure change over 24 h", "mmHg"),
    "temperature_mean": ("Average temperature", "°C"),
    "lactate_max": ("Highest lactate", "mmol/L"),
    "creatinine_max": ("Highest creatinine", "mg/dL"),
    "urea_nitrogen_max": ("Highest urea nitrogen", "mg/dL"),
    "white_cells_max": ("Highest white cell count", "K/µL"),
    "platelets_min": ("Lowest platelet count", "K/µL"),
    "bicarbonate_min": ("Lowest bicarbonate", "mEq/L"),
}


_VITAL_TEXT = {"heart_rate": ("heart rate", "/min"), "resp_rate": ("breathing rate", "/min"), "spo2": ("oxygen saturation", "%"),
               "sbp": ("systolic blood pressure", "mmHg"), "temperature": ("temperature", "°C")}
for _v in VITALS:
    _text, _unit = _VITAL_TEXT[_v]
    LABELS[f"{_v}_now"] = (f"{_text.capitalize()} now", _unit)
    LABELS.setdefault(f"{_v}_mean", (f"Average {_text}", _unit))
    LABELS.setdefault(f"{_v}_change", (f"Change in {_text}", _unit))
for _lab, _text, _unit in (("lactate", "lactate", "mmol/L"), ("creatinine", "creatinine", "mg/dL"), ("urea_nitrogen", "urea nitrogen", "mg/dL"),
                           ("white_cells", "white cell count", "K/µL"), ("platelets", "platelet count", "K/µL"), ("bicarbonate", "bicarbonate", "mEq/L")):
    LABELS[f"{_lab}_last"] = (f"Latest {_text}", _unit)


def build_model():
    return make_pipeline(
        SimpleImputer(strategy="median"), StandardScaler(),
        LogisticRegression(C=REGULARISATION, max_iter=2000),
    )


def fitted_numbers(model, patients, hospitals, features=FEATURES):
    """Keep only the fitted numbers, so that scoring needs no patient data."""
    impute, scale, logistic = (step for _, step in model.steps)
    return {
        "note": "Research prototype trained on the open eICU demo (ODbL). Not for clinical use.",
        "trained_on": {"patients": int(patients), "hospitals": int(hospitals)},
        "features": list(features),
        "median": impute.statistics_.tolist(),
        "mean": scale.mean_.tolist(),
        "scale": scale.scale_.tolist(),
        "weight": logistic.coef_[0].tolist(),
        "intercept": float(logistic.intercept_[0]),
    }


def level(risk, limits=(HIGH, MEDIUM)):
    return "high" if risk >= limits[0] else "medium" if risk >= limits[1] else "low"


def score(model, row, limits=(HIGH, MEDIUM)):
    """Score one patient with the exported model and list what moved the score."""
    names = model["features"]
    raw = np.array([row[n] for n in names], dtype=float)
    missing = np.isnan(raw)
    value = np.where(missing, model["median"], raw)
    effect = (value - model["mean"]) / model["scale"] * model["weight"]
    risk = float(1 / (1 + np.exp(-(model["intercept"] + effect.sum()))))
    reasons = [
        {"label": LABELS[n][0], "unit": LABELS[n][1], "value": round(float(value[i]), 1),
         "average": round(model["mean"][i], 1), "effect": round(float(effect[i]), 3)}
        for i, n in enumerate(names) if not missing[i]
    ]
    reasons.sort(key=lambda r: -abs(r["effect"]))
    return {"risk": risk, "level": level(risk, limits), "reasons": reasons,
            "missing": [LABELS[n][0] for i, n in enumerate(names) if missing[i]]}