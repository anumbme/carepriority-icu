"""Logistic regression that can explain each score."""
import json

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import FEATURES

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


def build_model():
    return make_pipeline(
        SimpleImputer(strategy="median"), StandardScaler(),
        LogisticRegression(C=REGULARISATION, max_iter=2000),
    )


def export(model, path, patients, hospitals):
    """Save only the fitted numbers, so that scoring needs no patient data."""
    impute, scale, logistic = (step for _, step in model.steps)
    content = {
        "note": "Research prototype trained on the open eICU demo (ODbL). Not for clinical use.",
        "trained_on": {"patients": int(patients), "hospitals": int(hospitals)},
        "features": FEATURES,
        "median": impute.statistics_.tolist(),
        "mean": scale.mean_.tolist(),
        "scale": scale.scale_.tolist(),
        "weight": logistic.coef_[0].tolist(),
        "intercept": float(logistic.intercept_[0]),
    }
    path.write_text(json.dumps(content, indent=2) + "\n", encoding="utf-8")


def level(risk):
    return "high" if risk >= HIGH else "medium" if risk >= MEDIUM else "low"


def score(model, row):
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
    return {"risk": risk, "level": level(risk), "reasons": reasons,
            "missing": [LABELS[n][0] for i, n in enumerate(names) if missing[i]]}