"""Write the demo dashboard as one HTML file that works offline."""
import json
from pathlib import Path

from . import monitor
from .data import LABS, VITALS, make_features
from .model import score
from .synthetic import END, START, patients

TEMPLATE = Path(__file__).with_name("template.html")


def _short(result):
    reasons = [r for r in result["reasons"] if r["effect"] >= 0.05][:4]
    return {"risk": round(result["risk"], 3), "level": result["level"], "reasons": [
        {k: r[k] for k in ("label", "unit", "value", "average")} for r in reasons]}


def _hour(trained, grid, labs, age, hour):
    """Everything the models say at this hour, using only what was known by then."""
    row = monitor.features(grid, labs, age, hour)
    return {"warning": _short(score(trained["warning"], row, monitor.LIMITS)),
            "forecast": {v: monitor.predict_vital(trained, v, row) for v in VITALS}}


def build(fitted, trained, results, target):
    people = []
    for number, (name, story, events) in enumerate(patients(), start=1):
        grid, labs = monitor.hourly_grid(events, END), events[events["name"].isin(LABS)]
        people.append({
            "name": name, "bed": f"Bed {number:02d}", **{k: story[k] for k in ("reason", "age", "sex", "conditions", "medication", "allergies", "events")},
            "vitals": {v: grid[i].tolist() for i, v in enumerate(VITALS)},
            "labs": {lab: labs.loc[labs["name"] == lab, ["hour", "value"]].to_numpy().tolist() for lab in LABS},
            "stay": _short(score(fitted, make_features(events, story["age"]))),
            "hours": [_hour(trained, grid, labs, story["age"], h) for h in range(START, END + 1)],
        })
    stay, warn = results["stay"], results["warning"]
    content = {"patients": people, "start": START, "end": END, "danger": monitor.DANGER, "limits": monitor.LIMITS, "test": {
        "warning_auc": warn["auc_in_unseen_hospitals"]["CarePriority warning"]["auc"],
        "simple_auc": warn["auc_in_unseen_hospitals"]["Simple vital-sign score"]["auc"],
        "missed": warn["levels"]["low"]["danger_followed"], "danger": warn["new_danger_values"],
        "patients": warn["patients"], "stay_auc": stay["auc_in_unseen_hospitals"]["CarePriority model"]["auc"]}}
    text = json.dumps(content, ensure_ascii=False).replace("<", "\\u003c")
    target.write_text(TEMPLATE.read_text(encoding="utf-8").replace("__DATA__", text), encoding="utf-8", newline="\n")
    return people
