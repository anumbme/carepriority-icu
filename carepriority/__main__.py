"""Command line: python -m carepriority evaluate|dashboard"""
import argparse
import json
from pathlib import Path

from . import dashboard, evaluate, model, monitor
from .data import FEATURES, load_cohort

ROOT = Path(__file__).resolve().parent.parent
STAY_MODEL, MONITOR_MODEL, RESULTS = ROOT / "model.json", ROOT / "monitor.json", ROOT / "results.json"


def save(content, path):
    path.write_text(json.dumps(content, indent=2) + "\n", encoding="utf-8", newline="\n")


def main():
    parser = argparse.ArgumentParser(prog="carepriority", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    test = commands.add_parser("evaluate", help="test on unseen hospitals, then train the final models")
    test.add_argument("data", type=Path, help="folder with the eICU demo files")
    commands.add_parser("dashboard", help="build the demo dashboard with made-up patients")
    args = parser.parse_args()

    if args.command == "evaluate":
        stays, moments = load_cohort(args.data), monitor.load_moments(args.data)
        results = {"stay": evaluate.evaluate(stays), "warning": monitor.check_warnings(moments), "forecast": monitor.check_forecasts(moments)}
        save(results, RESULTS)
        evaluate.plot(results["stay"], ROOT / "figures" / "auc.png")
        final = model.build_model().fit(stays[FEATURES].to_numpy(float), stays["died"].to_numpy())
        save(model.fitted_numbers(final, len(stays), stays["hospital"].nunique()), STAY_MODEL)
        save(monitor.train(moments), MONITOR_MODEL)
        print(json.dumps(results, indent=2))
    else:
        target = ROOT / "docs" / "index.html"
        content = [json.loads(p.read_text(encoding="utf-8")) for p in (STAY_MODEL, MONITOR_MODEL, RESULTS)]
        for p in dashboard.build(*content, target):
            chances = " ".join(f"{h['warning']['risk']:4.0%}" for h in p["hours"])
            print(f"{p['name']}  stay {p['stay']['risk']:4.0%}  next 6 h: {chances}")
        print(f"Saved {target}")


if __name__ == "__main__":
    main()
