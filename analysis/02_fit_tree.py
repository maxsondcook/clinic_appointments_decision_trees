"""Step 2: fit v1, one classification tree, on the training appointments.

Features: all seven appointment fields. Depth is capped at 3 and each
leaf must hold at least 15 training rows, so the tree can use a few
splits without memorizing 280 appointments.

Outcome: 1 = no-show, 0 = checked-in.
"""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.tree import DecisionTreeClassifier, export_text

OUT_DIR = Path(__file__).resolve().parent
TRAIN_PATH = OUT_DIR / "train.csv"
MODEL_PATH = OUT_DIR / "v1_tree.joblib"
RANDOM_STATE = 42

FEATURES = [
    "lead_time_days",
    "prior_no_shows",
    "age",
    "distance_miles",
    "sms_reminder",
    "new_patient",
    "appointment_hour",
]


def main() -> None:
    train = pd.read_csv(TRAIN_PATH)
    X = train[FEATURES]
    y = (train["no_show"] == "no-show").astype(int)

    tree = DecisionTreeClassifier(
        max_depth=3,
        min_samples_leaf=15,
        random_state=RANDOM_STATE,
    )
    tree.fit(X, y)

    print(f"Training rows: {len(train)}")
    print(f"max_depth={tree.get_depth()}, leaves={tree.get_n_leaves()}")
    print(f"Training accuracy: {tree.score(X, y):.3f}")
    print()
    print("Feature importances (share of Gini decrease):")
    for name, importance in sorted(
        zip(FEATURES, tree.feature_importances_), key=lambda pair: -pair[1]
    ):
        print(f"  {name}: {importance:.3f}")
    print()
    print(export_text(tree, feature_names=FEATURES, decimals=1, show_weights=True))

    joblib.dump({"model": tree, "features": FEATURES}, MODEL_PATH)
    print(f"Wrote {MODEL_PATH.name}")


if __name__ == "__main__":
    main()
