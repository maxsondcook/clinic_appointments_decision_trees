"""Step 1: stratified 70/30 train/test split of clinic appointments.

The test set is 30% of the 400 appointments. Stratifying on `no_show`
keeps the no-show rate about the same in both parts. Everything is fit
on the training set; the test set is only for evaluating fit.
"""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

DATA_PATH = Path(__file__).resolve().parents[1] / "Data" / "clinic_appointments.csv"
OUT_DIR = Path(__file__).resolve().parent
RANDOM_STATE = 42
TEST_SIZE = 0.30


def no_show_summary(frame: pd.DataFrame, name: str) -> None:
    n = len(frame)
    n_noshow = int((frame["no_show"] == "no-show").sum())
    rate = n_noshow / n
    print(f"{name}: {n} appointments, {n_noshow} no-shows ({rate:.1%})")


def main() -> None:
    df = pd.read_csv(DATA_PATH)
    print(f"All appointments: {len(df)} rows, {df.shape[1]} columns")
    no_show_summary(df, "Full data")

    train, test = train_test_split(
        df,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=df["no_show"],
    )

    print()
    no_show_summary(train, "Training (70%)")
    no_show_summary(test, "Test (30%)")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    train_path = OUT_DIR / "train.csv"
    test_path = OUT_DIR / "test.csv"
    train.to_csv(train_path, index=False)
    test.to_csv(test_path, index=False)
    print()
    print(f"Wrote {train_path.name} and {test_path.name}")


if __name__ == "__main__":
    main()
