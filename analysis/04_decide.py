"""Step 4: overbook if v1 predicts a no-show, otherwise hold the slot."""

from pathlib import Path

import joblib
import pandas as pd

OUT_DIR = Path(__file__).resolve().parent

FEATURES = [
    "lead_time_days",
    "prior_no_shows",
    "age",
    "distance_miles",
    "sms_reminder",
    "new_patient",
    "appointment_hour",
]

APPOINTMENTS = {
    "D": {
        "lead_time_days": 21,
        "prior_no_shows": 1,
        "age": 27,
        "distance_miles": 9.5,
        "sms_reminder": 0,
        "new_patient": 1,
        "appointment_hour": 15,
    },
    "E": {
        "lead_time_days": 3,
        "prior_no_shows": 0,
        "age": 61,
        "distance_miles": 2.0,
        "sms_reminder": 1,
        "new_patient": 0,
        "appointment_hour": 9,
    },
}


def load_tree():
    bundle = joblib.load(OUT_DIR / "v1_tree.joblib")
    return bundle["model"], bundle["features"]


def decide(appointment: dict, tree, features) -> str:
    """Return 'overbook' if v1 predicts a no-show, otherwise 'hold'."""
    row = pd.DataFrame([appointment])[features]
    prediction = int(tree.predict(row)[0])
    return "overbook" if prediction == 1 else "hold"


def describe_path(appointment: dict, tree, features) -> None:
    row = pd.DataFrame([appointment])[features]
    node_ids = tree.decision_path(row).indices
    feature = tree.tree_.feature
    threshold = tree.tree_.threshold
    value = tree.tree_.value
    for node in node_ids[:-1]:
        name = features[feature[node]]
        cut = threshold[node]
        observed = appointment[name]
        side = "<=" if observed <= cut else ">"
        print(f"  {name} {observed:g} {side} {cut:.1f}")
    leaf = int(node_ids[-1])
    n = int(tree.tree_.n_node_samples[leaf])
    share = value[leaf].ravel()
    show_n = round(share[0] * n)
    noshow_n = round(share[1] * n)
    print(
        f"  leaf {leaf}: {show_n} checked-in, {noshow_n} no-show "
        f"out of {n} training appointments"
    )


def main() -> None:
    tree, features = load_tree()
    for label, appointment in APPOINTMENTS.items():
        decision = decide(appointment, tree, features)
        print(f"{label}: {decision}")
        describe_path(appointment, tree, features)
        print()


if __name__ == "__main__":
    main()
