"""Test the model on hospitals it has never seen."""
import numpy as np
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from .data import FEATURES
from .model import build_model, level

FOLDS, REPEATS, BOOTSTRAPS, SHUFFLES = 5, 10, 500, 50


def splits(table, repeats=REPEATS):
    """Training and test rows; a hospital is never in both."""
    y, hospital = table["died"].to_numpy(), table["hospital"].to_numpy()
    for seed in range(repeats):
        folds = StratifiedGroupKFold(FOLDS, shuffle=True, random_state=seed)
        yield from folds.split(y, y, hospital)


def predict(table, columns, parts, y=None):
    """One array of predictions per split, always for hospitals left out of training."""
    x = table[columns].to_numpy(float)
    y = table["died"].to_numpy() if y is None else y
    return [build_model().fit(x[train], y[train]).predict_proba(x[test])[:, 1] for train, test in parts]


def mean_auc(predictions, parts, y, weight=None):
    """AUC inside each test group, then averaged.

    Predictions of different training runs are not mixed: their levels differ
    slightly, which would push the AUC of a model without skill below 0.5.
    """
    values = []
    for p, (_, test) in zip(predictions, parts):
        w = None if weight is None else weight[test]
        if len(set(y[test] if w is None else y[test][w > 0])) == 2:
            values.append(roc_auc_score(y[test], p, sample_weight=w))
    return float(np.mean(values))


def _hospital_weights(table):
    """Resample whole hospitals: patients of one hospital are not independent."""
    rng = np.random.default_rng(0)
    names, position = np.unique(table["hospital"], return_inverse=True)
    for _ in range(BOOTSTRAPS):
        yield np.bincount(rng.integers(len(names), size=len(names)), minlength=len(names))[position].astype(float)


def evaluate(table):
    y, parts = table["died"].to_numpy(), list(splits(table))
    simple = table["vital_sign_score"].to_numpy(float)
    scores = {
        "CarePriority model": predict(table, FEATURES, parts),
        "Simple vital-sign score": [simple[test] for _, test in parts],
        "Age only": predict(table, ["age"], parts),
    }
    resampled = {name: [] for name in scores}
    for weight in _hospital_weights(table):
        for name, p in scores.items():
            resampled[name].append(mean_auc(p, parts, y, weight))

    def interval(values):
        return [round(float(v), 3) for v in np.percentile(values, [2.5, 97.5])]

    model = np.array(resampled["CarePriority model"])
    few = parts[:FOLDS]
    rng = np.random.default_rng(1)
    shuffled = []
    for _ in range(SHUFFLES):
        wrong = rng.permutation(y)
        shuffled.append(mean_auc(predict(table, FEATURES, few, wrong), few, wrong))

    risk = np.zeros(len(y))
    for p, (_, test) in zip(scores["CarePriority model"], parts):
        risk[test] += p / REPEATS
    levels = np.array([level(r) for r in risk])
    x, lead = table[FEATURES].to_numpy(float), table.loc[table["died"] == 1, "hours_after_prediction"]
    return {
        "patients": len(y), "hospitals": int(table["hospital"].nunique()), "deaths": int(y.sum()),
        "hours_from_prediction_to_death": {"shortest": round(float(lead.min()), 1), "median": round(float(lead.median()), 1)},
        "auc_in_unseen_hospitals": {
            name: {"auc": round(mean_auc(p, parts, y), 3), "range": interval(resampled[name])} for name, p in scores.items()},
        "auc_gain_of_model_over": {
            name: interval(model - np.array(resampled[name])) for name in scores if name != "CarePriority model"},
        "auc_with_shuffled_outcomes": round(float(np.mean(shuffled)), 3),
        "auc_on_training_data": round(float(roc_auc_score(y, build_model().fit(x, y).predict_proba(x)[:, 1])), 3),
        "brier_score": round(float(brier_score_loss(y, risk)), 4),
        "brier_score_if_everyone_gets_the_average": round(float(y.mean() * (1 - y.mean())), 4),
        "levels": {k: {"patients": int((levels == k).sum()), "died": int(y[levels == k].sum()),
                       "average_predicted_risk": round(float(risk[levels == k].mean()), 3) if (levels == k).any() else None}
                   for k in ("high", "medium", "low")},
    }

def plot(result, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = list(result["auc_in_unseen_hospitals"].items())[::-1]
    fig, ax = plt.subplots(figsize=(8, 2.9))
    ax.axvline(0.5, color="#666666", lw=1, ls="--")
    for i, (name, r) in enumerate(rows):
        color = "#257de0" if name.startswith("Care") else "#8a8a8a"
        ax.plot(r["range"], [i, i], color=color, lw=2, solid_capstyle="round")
        ax.plot(r["auc"], i, "o", ms=9, color=color, mec="white", mew=2)
        ax.text(r["auc"], i + 0.2, f"{r['auc']:.2f}", ha="center", color="#191919")
    ax.text(0.49, -0.62, "guessing", ha="right", va="bottom", color="#666666", fontsize=9)
    ax.set(yticks=range(len(rows)), yticklabels=[n for n, _ in rows], ylim=(-0.65, len(rows) - 0.4), xlim=(0.4, 1))
    ax.set_xlabel("AUC in unseen hospitals (1.0 = perfect); line = 95 % range", color="#666666")
    ax.set_title(f"How well later deaths are ranked: {result['patients']} patients, {result['deaths']} deaths",
                 loc="left", fontsize=11, color="#191919")
    ax.tick_params(length=0, colors="#444444")
    ax.grid(axis="x", color="#e7e7e7")
    ax.set_axisbelow(True)
    for side in ax.spines.values():
        side.set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)