"""Save small training-data summaries the app uses to put an order in context.

Run once from the repository root (needs data/historical_data.csv):

    python -m src.make_context_stats

Writes artifacts/context_stats.json: average delivery minutes by hour and by day of week, and the
median of every numeric input, all from the TRAINING split only (same rows as the model).
The app only reads this file; nothing in the app text is typed in by hand.
"""
import json
import os

from src.data import prepare_data
from src.preprocessing import NUMERIC_FEATURES

OUT = "artifacts/context_stats.json"


def compute_stats(X, y) -> dict:
    def by(col):
        g = y.groupby(X[col])
        return {str(int(k)): {"mean": float(v.mean()), "n": int(len(v))} for k, v in g}

    return {
        "n_rows": int(len(y)),
        "overall_mean_minutes": float(y.mean()),
        "by_hour": by("hour"),
        "by_day": by("day_of_week"),
        "numeric_median": {c: float(X[c].median()) for c in NUMERIC_FEATURES},
    }


if __name__ == "__main__":
    X_train, y_train, _, _ = prepare_data()
    stats = compute_stats(X_train, y_train)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(stats, f, indent=2)
    print(f"saved {OUT}: {stats['n_rows']} training rows, mean {stats['overall_mean_minutes']:.1f} min")
