"""Step 3: evaluate baseline and v1 on the held-out test appointments.

Positive class is no-show. Baseline predicts checked-in (show) for every
appointment, which is the clinic's current policy of holding every slot.
"""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_score,
    recall_score,
)

OUT_DIR = Path(__file__).resolve().parent


def metrics(y_true, y_pred, name: str) -> None:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    print(f"{name}")
    print(f"  TN={tn}  FP={fp}  FN={fn}  TP={tp}")
    print(f"  accuracy  {accuracy_score(y_true, y_pred):.3f}")
    print(f"  precision {precision_score(y_true, y_pred, zero_division=0):.3f}")
    print(f"  recall    {recall_score(y_true, y_pred, zero_division=0):.3f}")


def main() -> None:
    bundle = joblib.load(OUT_DIR / "v1_tree.joblib")
    tree = bundle["model"]
    features = bundle["features"]

    train = pd.read_csv(OUT_DIR / "train.csv")
    test = pd.read_csv(OUT_DIR / "test.csv")

    y_train = (train["no_show"] == "no-show").astype(int)
    y_test = (test["no_show"] == "no-show").astype(int)

    v1_train = tree.predict(train[features])
    v1_test = tree.predict(test[features])
    baseline_test = pd.Series(0, index=test.index)

    print(f"Test appointments: {len(test)} ({int(y_test.sum())} no-shows)")
    print()
    metrics(y_test, baseline_test, "Baseline on test (predict show for everyone)")
    print()
    metrics(y_test, v1_test, "v1 on test")
    print()
    print(
        f"v1 accuracy: training {accuracy_score(y_train, v1_train):.3f}, "
        f"test {accuracy_score(y_test, v1_test):.3f}"
    )


if __name__ == "__main__":
    main()
