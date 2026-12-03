"""Charts and tables for the clinic-manager slides.

Figures land in model_viewing/. Annual dollars use an assumed volume of
5,000 appointments a year (20 slots a day, 250 clinic days). The data
file does not state the clinic's real volume.
"""

from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score
from sklearn.tree import plot_tree

ROOT = Path(__file__).resolve().parents[1]
ANALYSIS = Path(__file__).resolve().parent
OUT = ROOT / "model_viewing"
OUT.mkdir(parents=True, exist_ok=True)

ANNUAL_APPOINTMENTS = 5000
CELL_VALUE = {"TN": 0, "FP": -60, "FN": -120, "TP": 0}


def style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.size": 11,
            "axes.titlesize": 13,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "black",
            "axes.labelcolor": "black",
            "xtick.color": "black",
            "ytick.color": "black",
            "text.color": "black",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def save(fig, name: str) -> None:
    path = OUT / name
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(path.name)


def main() -> None:
    style()
    full = pd.read_csv(ROOT / "Data" / "clinic_appointments.csv")
    train = pd.read_csv(ANALYSIS / "train.csv")
    test = pd.read_csv(ANALYSIS / "test.csv")
    bundle = joblib.load(ANALYSIS / "v1_tree.joblib")
    tree, features = bundle["model"], bundle["features"]

    y_train = (train["no_show"] == "no-show").astype(int)
    y_test = (test["no_show"] == "no-show").astype(int)
    pred_train = tree.predict(train[features])
    pred_test = tree.predict(test[features])
    baseline = pd.Series(0, index=test.index)

    split_table(full, train, test)
    tree_picture(tree, features)
    fit_tables(y_train, y_test, pred_train, pred_test, baseline)
    decisions(tree, features)
    value_tables(y_test, pred_test, baseline)


def noshow_rate(frame: pd.DataFrame) -> float:
    return (frame["no_show"] == "no-show").mean()


def split_table(full, train, test) -> None:
    rows = []
    for name, frame in [("Full data", full), ("Training (70%)", train), ("Test (30%)", test)]:
        n = len(frame)
        k = int((frame["no_show"] == "no-show").sum())
        rows.append(
            {
                "set": name,
                "appointments": n,
                "no_shows": k,
                "checked_in": n - k,
                "no_show_rate": round(k / n, 4),
            }
        )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "01_split.csv", index=False)

    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    ax.axis("off")
    display = [
        [r["set"], f"{r['appointments']}", f"{r['no_shows']}", f"{r['no_show_rate']:.1%}"]
        for r in rows
    ]
    col = ax.table(
        cellText=display,
        colLabels=["Set", "Appointments", "No-shows", "No-show rate"],
        loc="center",
        cellLoc="center",
    )
    col.auto_set_font_size(False)
    col.set_fontsize(11)
    col.scale(1.15, 1.6)
    ax.set_title("Data split: clinic_appointments.csv, stratified on no-show", pad=12)
    save(fig, "01_split.png")

    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    labels = ["Training\n280", "Test\n120"]
    checked = [rows[1]["checked_in"], rows[2]["checked_in"]]
    missed = [rows[1]["no_shows"], rows[2]["no_shows"]]
    ax.bar(labels, checked, color="#4c4c4c", label="Checked in")
    ax.bar(labels, missed, bottom=checked, color="#b0b0b0", label="No-show")
    ax.set_ylabel("Appointments")
    ax.set_title("70/30 split, no-show rate held near 23%")
    ax.legend(frameon=False)
    save(fig, "01_split_bars.png")


def tree_picture(tree, features) -> None:
    spec = pd.DataFrame(
        [
            {"item": "Outcome", "choice": "no_show (no-show vs checked-in)"},
            {"item": "Model", "choice": "Classification decision tree (v1)"},
            {"item": "Features offered", "choice": ", ".join(features)},
            {"item": "Features the tree splits on", "choice": "prior_no_shows, sms_reminder"},
            {"item": "max_depth", "choice": "3"},
            {"item": "min_samples_leaf", "choice": "15"},
            {"item": "Depth reached", "choice": str(tree.get_depth())},
            {"item": "Leaves", "choice": str(tree.get_n_leaves())},
            {"item": "Training rows", "choice": "280"},
        ]
    )
    spec.to_csv(OUT / "02_model_spec.csv", index=False)

    fig, ax = plt.subplots(figsize=(12, 6))
    plot_tree(
        tree,
        feature_names=features,
        class_names=["checked-in", "no-show"],
        filled=False,
        impurity=False,
        proportion=True,
        rounded=False,
        fontsize=9,
        ax=ax,
    )
    ax.set_title("v1 classification tree (trained on 280 appointments)")
    save(fig, "02_tree.png")


def fit_tables(y_train, y_test, pred_train, pred_test, baseline) -> None:
    def pack(y, pred):
        tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
        return {
            "TN": int(tn),
            "FP": int(fp),
            "FN": int(fn),
            "TP": int(tp),
            "accuracy": round(accuracy_score(y, pred), 3),
            "precision_no_show": round(precision_score(y, pred, zero_division=0), 3),
            "recall_no_show": round(recall_score(y, pred, zero_division=0), 3),
        }

    rows = {
        "baseline_test": pack(y_test, baseline),
        "v1_test": pack(y_test, pred_test),
        "v1_train": pack(y_train, pred_train),
    }
    pd.DataFrame(rows).T.to_csv(OUT / "03_fit.csv")

    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.6))
    for ax, key, title in zip(
        axes,
        ["baseline_test", "v1_test"],
        ["Baseline on test", "v1 on test"],
    ):
        r = rows[key]
        grid = [[r["TN"], r["FP"]], [r["FN"], r["TP"]]]
        ax.imshow([[0, 1], [2, 3]], cmap="Greys", vmin=0, vmax=6)
        ax.set_xticks([0, 1], ["Pred show", "Pred no-show"])
        ax.set_yticks([0, 1], ["Came", "No-show"])
        for (i, j), val in zip([(0, 0), (0, 1), (1, 0), (1, 1)], [r["TN"], r["FP"], r["FN"], r["TP"]]):
            label = ["TN", "FP", "FN", "TP"][i * 2 + j]
            ax.text(j, i, f"{label}\n{val}", ha="center", va="center", fontsize=12, color="black")
        ax.set_title(title)
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(True)
    fig.suptitle("Confusion matrices, 120 test appointments", y=1.02)
    save(fig, "03_confusion.png")

    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    metrics = ["accuracy", "precision_no_show", "recall_no_show"]
    nice = ["Accuracy", "Precision\n(no-show)", "Recall\n(no-show)"]
    x = range(len(metrics))
    width = 0.36
    ax.bar([i - width / 2 for i in x], [rows["baseline_test"][m] for m in metrics], width, color="#b0b0b0", label="Baseline")
    ax.bar([i + width / 2 for i in x], [rows["v1_test"][m] for m in metrics], width, color="#4c4c4c", label="v1")
    ax.set_xticks(list(x), nice)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score on test appointments")
    ax.set_title("Baseline vs v1 on appointments the tree never saw")
    ax.legend(frameon=False)
    save(fig, "03_metrics.png")

    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    acc = [rows["v1_train"]["accuracy"], rows["v1_test"]["accuracy"]]
    ax.bar(["Training\n280 rows", "Test\n120 rows"], acc, color="#4c4c4c")
    ax.set_ylim(0, 1.05)
    for i, val in enumerate(acc):
        ax.text(i, val + 0.02, f"{val:.3f}", ha="center")
    ax.set_ylabel("Accuracy")
    ax.set_title("v1 training accuracy is not above test accuracy")
    save(fig, "03_train_vs_test.png")


def decisions(tree, features) -> None:
    appointments = pd.DataFrame(
        [
            {
                "appointment": "D",
                "lead_time_days": 21,
                "prior_no_shows": 1,
                "age": 27,
                "distance_miles": 9.5,
                "sms_reminder": 0,
                "new_patient": 1,
                "appointment_hour": 15,
            },
            {
                "appointment": "E",
                "lead_time_days": 3,
                "prior_no_shows": 0,
                "age": 61,
                "distance_miles": 2.0,
                "sms_reminder": 1,
                "new_patient": 0,
                "appointment_hour": 9,
            },
        ]
    )
    pred = tree.predict(appointments[features])
    leaves = tree.apply(appointments[features])
    appointments["prediction"] = ["no-show" if p == 1 else "show" for p in pred]
    appointments["decision"] = ["overbook" if p == 1 else "hold" for p in pred]
    appointments["leaf_id"] = leaves
    appointments["leaf_training_no_show_rate"] = [
        round(float(tree.tree_.value[leaf].ravel()[1]), 3) for leaf in leaves
    ]
    appointments.to_csv(OUT / "04_decisions.csv", index=False)

    fig, ax = plt.subplots(figsize=(8.2, 2.6))
    ax.axis("off")
    display = appointments[
        ["appointment", "prior_no_shows", "sms_reminder", "leaf_id", "prediction", "decision"]
    ]
    col = ax.table(
        cellText=display.values,
        colLabels=["Appointment", "Prior no-shows", "Text sent", "Leaf", "v1 predicts", "Decision"],
        loc="center",
        cellLoc="center",
    )
    col.auto_set_font_size(False)
    col.set_fontsize(11)
    col.scale(1.15, 1.8)
    ax.set_title("Rule: overbook if v1 predicts a no-show, otherwise hold", pad=8)
    save(fig, "04_decisions.png")


def dollars(tn, fp, fn, tp) -> int:
    return tn * CELL_VALUE["TN"] + fp * CELL_VALUE["FP"] + fn * CELL_VALUE["FN"] + tp * CELL_VALUE["TP"]


def value_tables(y_test, pred_test, baseline) -> None:
    n = len(y_test)
    records = []
    for name, pred in [("Baseline", baseline), ("v1", pred_test)]:
        tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0, 1]).ravel()
        total = dollars(tn, fp, fn, tp)
        per = total / n
        records.append(
            {
                "policy": name,
                "TN": int(tn),
                "FP": int(fp),
                "FN": int(fn),
                "TP": int(tp),
                "total_on_test": total,
                "per_appointment": round(per, 2),
                "assumed_annual_appointments": ANNUAL_APPOINTMENTS,
                "per_year": round(per * ANNUAL_APPOINTMENTS, 2),
            }
        )
    table = pd.DataFrame(records)
    table.to_csv(OUT / "05_value.csv", index=False)

    fig, ax = plt.subplots(figsize=(5.6, 3.8))
    vals = table["per_appointment"].tolist()
    bars = ax.bar(table["policy"], vals, color=["#b0b0b0", "#4c4c4c"])
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_ylabel("Value per test appointment ($)")
    ax.set_title("Holding every slot vs overbooking predicted no-shows")
    for bar, val, color in zip(bars, vals, ["black", "white"]):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val - 2.2,
            f"${val:.2f}",
            ha="center",
            color=color,
        )
    save(fig, "05_value_per_appointment.png")

    fig, ax = plt.subplots(figsize=(5.6, 3.8))
    year = table["per_year"].tolist()
    bars = ax.bar(table["policy"], [v / 1000 for v in year], color=["#b0b0b0", "#4c4c4c"])
    ax.set_ylabel("Value per year ($ thousands)")
    ax.set_ylim(-150, 15)
    ax.set_title(f"Same rates at {ANNUAL_APPOINTMENTS:,} appointments a year")
    for bar, val in zip(bars, year):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val / 1000 - 8,
            f"${val:,.0f}",
            ha="center",
            color="white",
        )
    save(fig, "05_value_per_year.png")


if __name__ == "__main__":
    main()
