
from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import balanced_accuracy_score

from compare_motion_normalization import (
    dominant_hand,
    make_features,
    dtw_distance
)

ROOT = Path(__file__).resolve().parents[2]


def class_scores(distances, labels, n_classes):
    scores = np.array([
        distances[labels == c].min()
        for c in range(n_classes)
    ])

    scale = np.median(scores)

    return scores / max(scale, 1e-8)


def main():
    dataset_path = (
        ROOT / "data/training/cuein_dataset.npz"
    )

    with np.load(
        dataset_path, allow_pickle=False
    ) as data:
        X = data["X"]
        y = data["y"]
        groups = data["signer_ids"]
        names = data["class_names"]

    n = len(X)
    n_classes = len(names)

    assert X.shape[1:] == (32, 106)
    assert np.isfinite(X).all()

    baseline = X.reshape(n, -1)

    wrist = np.asarray([
        make_features(x, "wrist_relative")
        for x in X
    ])

    dtw_sequences = []

    for x in X:
        hand, valid = dominant_hand(x)

        dtw_sequences.append(
            np.column_stack([
                hand.reshape(32, 42),
                valid.astype(float) * 0.25
            ])
        )

    dtw_sequences = np.asarray(dtw_sequences)

    print("Calculating pairwise distances...")

    D_base = np.zeros((n, n))
    D_wrist = np.zeros((n, n))
    D_dtw = np.zeros((n, n))

    for i in range(n):
        for j in range(i + 1, n):
            d1 = np.linalg.norm(
                baseline[i] - baseline[j]
            )

            d2 = np.linalg.norm(
                wrist[i] - wrist[j]
            )

            d3 = dtw_distance(
                dtw_sequences[i],
                dtw_sequences[j]
            )

            D_base[i, j] = D_base[j, i] = d1
            D_wrist[i, j] = D_wrist[j, i] = d2
            D_dtw[i, j] = D_dtw[j, i] = d3

    configurations = {
        "baseline": (1.0, 0.0, 0.0),
        "wrist_relative": (0.0, 1.0, 0.0),
        "dtw": (0.0, 0.0, 1.0),
        "equal_hybrid": (1/3, 1/3, 1/3),
        "baseline_dtw": (0.5, 0.0, 0.5),
        "wrist_dtw": (0.0, 0.5, 0.5),
        "baseline_wrist": (0.5, 0.5, 0.0),
        "motion_priority": (0.2, 0.3, 0.5),
        "shape_priority": (0.2, 0.5, 0.3),
        "baseline_priority": (0.5, 0.25, 0.25)
    }

    rows = []
    prediction_rows = []

    folds = list(
        LeaveOneGroupOut().split(X, y, groups)
    )

    for model, weights in configurations.items():
        print(f"Evaluating {model}...")

        predictions = np.full(n, -1)

        for train, test in folds:
            assert not (
                set(groups[train]) &
                set(groups[test])
            )

            assert len(
                np.unique(y[train])
            ) == n_classes

            for i in test:
                base_scores = class_scores(
                    D_base[i, train],
                    y[train],
                    n_classes
                )

                wrist_scores = class_scores(
                    D_wrist[i, train],
                    y[train],
                    n_classes
                )

                dtw_scores = class_scores(
                    D_dtw[i, train],
                    y[train],
                    n_classes
                )

                combined = (
                    weights[0] * base_scores +
                    weights[1] * wrist_scores +
                    weights[2] * dtw_scores
                )

                prediction = int(
                    np.argmin(combined)
                )

                predictions[i] = prediction

                prediction_rows.append({
                    "model": model,
                    "sample_index": i,
                    "signer_id": groups[i],
                    "actual": names[y[i]],
                    "predicted": names[prediction],
                    "correct": prediction == y[i]
                })

        row = {
            "model": model,
            "correct": int(
                (predictions == y).sum()
            ),
            "accuracy": (
                100 * (predictions == y).mean()
            ),
            "balanced_accuracy": (
                100 * balanced_accuracy_score(
                    y, predictions
                )
            )
        }

        for c, name in enumerate(names):
            row[str(name)] = (
                100 *
                (predictions[y == c] == c).mean()
            )

        rows.append(row)

    report = pd.DataFrame(rows)

    report = report.sort_values(
        ["balanced_accuracy", "accuracy"],
        ascending=False
    )

    predictions_df = pd.DataFrame(
        prediction_rows
    )

    output = (
        ROOT / "ml/evaluation/hybrid_experiments"
    )

    output.mkdir(parents=True, exist_ok=True)

    report.to_csv(
        output / "comparison.csv",
        index=False
    )

    predictions_df.to_csv(
        output / "predictions.csv",
        index=False
    )

    print("\n" + "=" * 65)
    print("HYBRID RECOGNITION COMPARISON")
    print("=" * 65)

    print(
        report.round(2).to_string(index=False)
    )

    print("\nHIGHEST RANKED CONFIGURATION")
    print(report.iloc[0].to_string())

    print("\nHELLO AND NO ERRORS")

    errors = predictions_df[
        (~predictions_df["correct"]) &
        (
            predictions_df["actual"]
            .isin(["hello", "no"])
        )
    ]

    print(errors.to_string(index=False))

    print(f"\nReports saved to: {output}")
    print("Existing model unchanged.")
    print("Independent validation still required.")
    print("HYBRID EXPERIMENT COMPLETED")


if __name__ == "__main__":
    main()
