
from pathlib import Path
import json

import numpy as np
import pandas as pd

from sklearn.model_selection import LeaveOneGroupOut

from compare_motion_normalization import (
    dominant_hand,
    make_features,
    dtw_distance
)

ROOT = Path(__file__).resolve().parents[2]

DATASET_PATH = (
    ROOT / "data/training/cuein_dataset.npz"
)

OUTPUT_DIR = (
    ROOT / "ml/evaluation/hybrid_calibration"
)

MODEL_DIR = ROOT / "ml/models/hybrid"

WRIST_WEIGHT = 0.5
DTW_WEIGHT = 0.5

MIN_COVERAGE = 0.80


def normalized_class_scores(
    distances, labels, n_classes
):
    scores = np.array([
        distances[labels == c].min()
        for c in range(n_classes)
    ])

    scale = max(float(np.median(scores)), 1e-8)

    return scores / scale


def build_dtw_sequence(sequence):
    hand, valid = dominant_hand(sequence)

    return np.column_stack([
        hand.reshape(32, 42),
        valid.astype(float) * 0.25
    ])


def calculate_distances(wrist, motion):
    n = len(wrist)

    D_wrist = np.zeros((n, n))
    D_dtw = np.zeros((n, n))

    for i in range(n):
        for j in range(i + 1, n):

            wrist_distance = np.linalg.norm(
                wrist[i] - wrist[j]
            )

            motion_distance = dtw_distance(
                motion[i], motion[j]
            )

            D_wrist[i, j] = wrist_distance
            D_wrist[j, i] = wrist_distance

            D_dtw[i, j] = motion_distance
            D_dtw[j, i] = motion_distance

    return D_wrist, D_dtw


def evaluate_thresholds(predictions):
    rows = []

    scores = predictions["best_score"].to_numpy()
    margins = predictions["margin"].to_numpy()
    correct = predictions["correct"].to_numpy(
        dtype=bool
    )

    score_thresholds = np.unique(
        np.concatenate([
            scores,
            [scores.max() + 1e-6]
        ])
    )

    margin_thresholds = np.unique(
        np.concatenate([
            [0.0],
            margins
        ])
    )

    for max_score in score_thresholds:
        for min_margin in margin_thresholds:

            accepted = (
                (scores <= max_score) &
                (margins >= min_margin)
            )

            accepted_count = int(accepted.sum())

            if accepted_count == 0:
                continue

            accepted_correct = int(
                (accepted & correct).sum()
            )

            accepted_wrong = int(
                (accepted & ~correct).sum()
            )

            rejected_correct = int(
                (~accepted & correct).sum()
            )

            rejected_wrong = int(
                (~accepted & ~correct).sum()
            )

            coverage = accepted_count / len(correct)

            rows.append({
                "max_score": float(max_score),
                "min_margin": float(min_margin),
                "accepted": accepted_count,
                "rejected": int(
                    len(correct) - accepted_count
                ),
                "accepted_correct": accepted_correct,
                "accepted_wrong": accepted_wrong,
                "rejected_correct": rejected_correct,
                "rejected_wrong": rejected_wrong,
                "coverage": coverage,
                "accepted_accuracy": (
                    accepted_correct / accepted_count
                )
            })

    return pd.DataFrame(rows)


def main():
    OUTPUT_DIR.mkdir(
        parents=True, exist_ok=True
    )

    MODEL_DIR.mkdir(
        parents=True, exist_ok=True
    )

    print("Loading CueIn training dataset...")

    with np.load(
        DATASET_PATH, allow_pickle=False
    ) as data:

        X = data["X"]
        y = data["y"]
        groups = data["signer_ids"]
        names = data["class_names"]

    n = len(X)
    n_classes = len(names)

    assert X.shape[1:] == (32, 106)
    assert len(y) == n
    assert len(groups) == n
    assert np.isfinite(X).all()

    print("Preparing wrist-relative features...")

    wrist = np.asarray([
        make_features(x, "wrist_relative")
        for x in X
    ])

    print("Preparing DTW sequences...")

    motion = np.asarray([
        build_dtw_sequence(x)
        for x in X
    ])

    print("Calculating pairwise distances...")

    D_wrist, D_dtw = calculate_distances(
        wrist, motion
    )

    print("Running signer-independent evaluation...")

    rows = []

    folds = LeaveOneGroupOut().split(
        X, y, groups
    )

    for fold, (train, test) in enumerate(
        folds, start=1
    ):

        assert not (
            set(groups[train]) &
            set(groups[test])
        )

        assert len(
            np.unique(y[train])
        ) == n_classes

        for i in test:

            wrist_scores = normalized_class_scores(
                D_wrist[i, train],
                y[train],
                n_classes
            )

            dtw_scores = normalized_class_scores(
                D_dtw[i, train],
                y[train],
                n_classes
            )

            combined = (
                WRIST_WEIGHT * wrist_scores +
                DTW_WEIGHT * dtw_scores
            )

            ranking = np.argsort(combined)

            best = int(ranking[0])
            second = int(ranking[1])

            best_score = float(combined[best])

            second_score = float(combined[second])

            margin = second_score - best_score

            row = {
                "fold": fold,
                "sample_index": i,
                "signer_id": groups[i],
                "actual": str(names[y[i]]),
                "predicted": str(names[best]),
                "second_choice": str(names[second]),
                "best_score": best_score,
                "second_score": second_score,
                "margin": margin,
                "correct": bool(best == y[i])
            }

            for c, name in enumerate(names):
                row[f"score_{name}"] = float(
                    combined[c]
                )

            rows.append(row)

    predictions = pd.DataFrame(rows)

    predictions = predictions.sort_values(
        "sample_index"
    ).reset_index(drop=True)

    assert len(predictions) == n

    assert predictions[
        "sample_index"
    ].nunique() == n

    print("Evaluating rejection thresholds...")

    thresholds = evaluate_thresholds(
        predictions
    )

    eligible = thresholds[
        thresholds["coverage"] >= MIN_COVERAGE
    ].copy()

    if eligible.empty:
        raise RuntimeError(
            "No threshold meets minimum coverage."
        )

    # Prefer fewer accepted mistakes.
    # Then retain as many correct predictions
    # as possible.

    eligible = eligible.sort_values(
        [
            "accepted_accuracy",
            "accepted_correct",
            "coverage",
            "max_score",
            "min_margin"
        ],
        ascending=[
            False, False, False, True, False
        ]
    )

    selected = eligible.iloc[0]

    max_score = float(selected["max_score"])
    min_margin = float(selected["min_margin"])

    predictions["accepted"] = (
        (predictions["best_score"] <= max_score) &
        (predictions["margin"] >= min_margin)
    )

    predictions["final_status"] = np.where(
        predictions["accepted"],
        "recognized",
        "uncertain"
    )

    predictions.to_csv(
        OUTPUT_DIR / "calibration_predictions.csv",
        index=False
    )

    thresholds.to_csv(
        OUTPUT_DIR / "threshold_comparison.csv",
        index=False
    )

    class_rows = []

    for name in names:
        subset = predictions[
            predictions["actual"] == name
        ]

        accepted = subset[
            subset["accepted"]
        ]

        class_rows.append({
            "sign": str(name),
            "samples": len(subset),
            "original_correct": int(
                subset["correct"].sum()
            ),
            "accepted": len(accepted),
            "accepted_correct": int(
                accepted["correct"].sum()
            ),
            "accepted_wrong": int(
                (~accepted["correct"]).sum()
            ),
            "rejected": int(
                len(subset) - len(accepted)
            )
        })

    class_report = pd.DataFrame(class_rows)

    class_report.to_csv(
        OUTPUT_DIR / "per_class_calibration.csv",
        index=False
    )

    config = {
        "model_name": "CueIn Wrist-DTW Hybrid",
        "model_version": "2.0-experimental",
        "input_shape": [32, 106],
        "class_names": [
            str(name) for name in names
        ],
        "wrist_weight": WRIST_WEIGHT,
        "dtw_weight": DTW_WEIGHT,
        "dtw_window": 5,
        "score_normalization": (
            "median_of_minimum_class_distances"
        ),
        "max_score": max_score,
        "min_margin": min_margin,
        "minimum_calibration_coverage": MIN_COVERAGE,
        "calibration_samples": int(n),
        "unique_signers": int(
            len(np.unique(groups))
        ),
        "calibration_method": (
            "leave_one_signer_out"
        ),
        "original_accuracy": float(
            predictions["correct"].mean()
        ),
        "accepted_accuracy": float(
            selected["accepted_accuracy"]
        ),
        "coverage": float(
            selected["coverage"]
        ),
        "independent_validation": False,
        "unknown_sign_validation": False,
        "live_webcam_validation": False,
        "experimental": True
    }

    with open(
        MODEL_DIR / "hybrid_config.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(config, file, indent=2)

    # Save reference features for live inference.
    # Original KNN model remains unchanged.

    np.savez_compressed(
        MODEL_DIR / "hybrid_reference_data.npz",
        wrist_features=wrist,
        dtw_sequences=motion,
        labels=y,
        class_names=names,
        signer_ids=groups
    )

    print("\n" + "=" * 65)
    print("HYBRID UNCERTAINTY CALIBRATION SUMMARY")
    print("=" * 65)

    print(f"\nTotal samples: {n}")

    print(
        "Unique signers:",
        len(np.unique(groups))
    )

    print(
        "Original correct predictions:",
        f"{predictions['correct'].sum()}/{n}"
    )

    print(
        "Original accuracy:",
        f"{100 * predictions['correct'].mean():.2f}%"
    )

    print(
        f"Maximum accepted score: {max_score:.8f}"
    )

    print(
        f"Minimum prediction margin: {min_margin:.8f}"
    )

    print(
        "Accepted samples:",
        int(selected["accepted"])
    )

    print(
        "Rejected samples:",
        int(selected["rejected"])
    )

    print(
        "Accepted correct:",
        int(selected["accepted_correct"])
    )

    print(
        "Accepted incorrect:",
        int(selected["accepted_wrong"])
    )

    print(
        "Rejected correct:",
        int(selected["rejected_correct"])
    )

    print(
        "Rejected incorrect:",
        int(selected["rejected_wrong"])
    )

    print(
        "Accepted accuracy:",
        f"{100 * selected['accepted_accuracy']:.2f}%"
    )

    print(
        "Coverage:",
        f"{100 * selected['coverage']:.2f}%"
    )

    print("\nPER-CLASS CALIBRATION")

    print(
        class_report.to_string(index=False)
    )

    print("\nREJECTED OR INCORRECT PREDICTIONS")

    attention = predictions[
        (~predictions["accepted"]) |
        (~predictions["correct"])
    ]

    print(
        attention[
            [
                "actual",
                "predicted",
                "second_choice",
                "best_score",
                "margin",
                "correct",
                "accepted"
            ]
        ].round(6).to_string(index=False)
    )

    print("\nMODEL STATUS")
    print("Hybrid reference data saved: YES")
    print("Hybrid configuration saved: YES")
    print("Provisional calibration: COMPLETED")
    print("Independent validation: NOT COMPLETED")
    print("Unknown-sign validation: NOT COMPLETED")
    print("Live webcam validation: NOT COMPLETED")
    print("Frontend connected: NO")
    print("Original KNN model: UNCHANGED")

    print(f"\nReports: {OUTPUT_DIR}")
    print(f"Hybrid model: {MODEL_DIR}")

    print(
        "\nHYBRID CALIBRATION COMPLETED"
    )


if __name__ == "__main__":
    main()
