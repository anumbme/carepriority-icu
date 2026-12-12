"""Command line: python -m carepriority evaluate|dashboard"""
import argparse
import json
from pathlib import Path

from . import dashboard, evaluate, model
from .data import FEATURES, load_cohort

ROOT = Path(__file__).resolve().parent.parent
MODEL = ROOT / "model.json"
RESULTS = ROOT / "results.json"


def main():
    parser = argparse.ArgumentParser(prog="carepriority", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    test = commands.add_parser("evaluate", help="test on unseen hospitals, then train the final model")
    test.add_argument("data", type=Path, help="folder with the eICU demo files")
    commands.add_parser("dashboard", help="build the demo dashboard with made-up patients")
    args = parser.parse_args()

    if args.command == "evaluate":
        table = load_cohort(args.data)
        result = evaluate.evaluate(table)
        RESULTS.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        evaluate.plot(result, ROOT / "figures" / "auc.png")
        final = model.build_model().fit(table[FEATURES].to_numpy(float), table["died"].to_numpy())
        model.export(final, MODEL, len(table), table["hospital"].nunique())
        print(json.dumps(result, indent=2))
    else:
        target = ROOT / "docs" / "index.html"
        fitted, result = (json.loads(p.read_text(encoding="utf-8")) for p in (MODEL, RESULTS))
        for patient in dashboard.build(fitted, result, target):
            print(f"{patient['risk']:.0%}  {patient['level']:<6}  {patient['name']}  {patient['story']}")
        print(f"Saved {target}")


if __name__ == "__main__":
    main()