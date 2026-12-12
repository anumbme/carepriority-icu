"""Write the demo dashboard as one HTML file that works offline."""
import json
from pathlib import Path

from .data import make_features
from .model import HIGH, MEDIUM, score
from .synthetic import VITAL_NAMES, patients

TEMPLATE = Path(__file__).with_name("template.html")


def build(model, result, target):
    queue = []
    for name, story, age, events in patients():
        patient = score(model, make_features(events, age))
        patient.update(name=name, story=story, age=age, risk=round(patient["risk"], 3))
        patient["vitals"] = {v: events.loc[events["name"] == v, "value"].tolist() for v in VITAL_NAMES}
        queue.append(patient)
    queue.sort(key=lambda p: -p["risk"])
    test = {"patients": result["patients"], "deaths": result["deaths"], "low_died": result["levels"]["low"]["died"],
            "auc": result["auc_in_unseen_hospitals"]["CarePriority model"]["auc"]}
    content = {"patients": queue, "high": HIGH, "medium": MEDIUM, "test": test}
    text = json.dumps(content, ensure_ascii=False).replace("<", "\\u003c")
    target.write_text(TEMPLATE.read_text(encoding="utf-8").replace("__DATA__", text), encoding="utf-8")
    return queue