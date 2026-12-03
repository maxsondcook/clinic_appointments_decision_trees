"""Step 5: dollar value of baseline vs v1 on the test appointments.

Value per cell, from the assignment cost table (positive class = no-show):
  TN  predict show, patient came        $0
  FP  predict no-show, patient came    -$60
  FN  predict show, patient missed    -$120
  TP  predict no-show, patient missed    $0
"""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import confusion_matrix

OUT_DIR = Path(__file__).resolve().parent
VALUE = {"TN": 0, "FP": -60, "FN": -120, "TP": 0}


def value_of(tn, fp, fn, tp) -> int:
    return tn * VALUE["TN"] + fp * VALUE["FP"] + fn * VALUE["FN"] + tp * VALUE["TP"]


def main() -> None:
    bundle = joblib.load(OUT_DIR / "v1_tree.joblib")
    tree, features = bundle["model"], bundle["features"]
    test = pd.read_csv(OUT_DIR / "test.csv")
    y = (test["no_show"] == "no-show").astype(int)
    n = len(test)

    policies = {
        "Baseline": pd.Series(0, index=test.index),
        "v1": tree.predict(test[features]),
    }
    for name, pred in policies.items():
        tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
        total = value_of(tn, fp, fn, tp)
        print(f"{name}: TN={tn} FP={fp} FN={fn} TP={tp}")
        print(f"  total ${total:,.0f} on {n} appointments")
        print(f"  per appointment ${total / n:,.2f}")
        print()


if __name__ == "__main__":
    main()
