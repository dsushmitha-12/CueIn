
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]

KNN_DIR = PROJECT_ROOT / "ml" / "evaluation" / "knn"

OUTPUT_DIR = (
    PROJECT_ROOT / "ml" / "evaluation" / "uncertainty"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# Load existing held-out predictions
predictions = pd.read_csv(
    KNN_DIR / "predictions.csv",
    dtype={
        "video_id": str,
        "signer_id": str
    }
)

required_columns = {
    "video_id",
    "signer_id",
    "actual_sign",
    "predicted_sign",
    "correct",
    "nearest_neighbor_distance"
}

if not required_columns.issubset(predictions.columns):
    raise ValueError("Required prediction columns are missing.")

if predictions.empty:
    raise ValueError("Prediction report is empty.")

if predictions["video_id"].duplicated().any():
    raise ValueError("Duplicate video IDs detected.")

correct = (
    predictions["actual_sign"]
    == predictions["predicted_sign"]
).to_numpy()

distances = predictions[
    "nearest_neighbor_distance"
].to_numpy(dtype=float)

if not np.isfinite(distances).all():
    raise ValueError("Invalid neighbor distances.")

if np.any(distances < 0):
    raise ValueError("Negative distances detected.")

if not correct.any():
    raise ValueError("No correct predictions available.")


# Display distance statistics
print("=" * 65)
print("CUEIN - KNN UNCERTAINTY ANALYSIS")
print("=" * 65)

print(f"\nTotal predictions: {len(predictions)}")

print(f"Correct predictions: {correct.sum()}")

print(f"Incorrect predictions: {(~correct).sum()}")

predictions["result"] = np.where(
    correct,
    "correct",
    "incorrect"
)

distance_summary = predictions.groupby(
    "result"
)["nearest_neighbor_distance"].agg(
    ["count", "min", "median", "mean", "max"]
)

print("\nDISTANCE STATISTICS")

print(distance_summary.round(4).to_string())

distance_summary.to_csv(
    OUTPUT_DIR / "distance_statistics.csv"
)


# Display individual predictions
print("\nINDIVIDUAL PREDICTION DISTANCES")

print(
    predictions[
        [
            "video_id",
            "actual_sign",
            "predicted_sign",
            "nearest_neighbor_distance",
            "result"
        ]
    ].sort_values(
        "nearest_neighbor_distance"
    ).round(4).to_string(index=False)
)


# Evaluate candidate rejection thresholds
thresholds = np.unique(
    np.concatenate([
        [0.0],
        distances
    ])
)

results = []

for threshold in thresholds:

    accepted = distances <= threshold

    rejected = ~accepted

    accepted_count = int(accepted.sum())

    rejected_count = int(rejected.sum())

    accepted_correct = int(
        (accepted & correct).sum()
    )

    accepted_incorrect = int(
        (accepted & ~correct).sum()
    )

    rejected_correct = int(
        (rejected & correct).sum()
    )

    rejected_incorrect = int(
        (rejected & ~correct).sum()
    )

    coverage = accepted_count / len(predictions)

    accepted_accuracy = (
        accepted_correct / accepted_count
        if accepted_count > 0
        else np.nan
    )

    correct_retention = (
        accepted_correct / correct.sum()
    )

    incorrect_rejection = (
        rejected_incorrect / (~correct).sum()
        if (~correct).sum() > 0
        else np.nan
    )

    results.append({
        "distance_threshold": float(threshold),
        "accepted_samples": accepted_count,
        "rejected_samples": rejected_count,
        "accepted_correct": accepted_correct,
        "accepted_incorrect": accepted_incorrect,
        "rejected_correct": rejected_correct,
        "rejected_incorrect": rejected_incorrect,
        "coverage": float(coverage),
        "accepted_accuracy": accepted_accuracy,
        "correct_retention": correct_retention,
        "incorrect_rejection": incorrect_rejection
    })


threshold_df = pd.DataFrame(results)

threshold_df.to_csv(
    OUTPUT_DIR / "threshold_analysis.csv",
    index=False
)


# Select a provisional threshold
# Retain at least 80% of correct predictions
# and accept at least 70% of all samples.

MIN_CORRECT_RETENTION = 0.80

MIN_COVERAGE = 0.70

candidates = threshold_df[
    (threshold_df["correct_retention"]
     >= MIN_CORRECT_RETENTION)
    &
    (threshold_df["coverage"]
     >= MIN_COVERAGE)
].copy()

if candidates.empty:
    raise ValueError(
        "No threshold meets the minimum requirements."
    )

candidates = candidates.sort_values(
    [
        "accepted_accuracy",
        "coverage",
        "distance_threshold"
    ],
    ascending=[False, False, True]
)

selected = candidates.iloc[0]

selected_threshold = float(
    selected["distance_threshold"]
)


# Save preliminary rejection configuration
configuration = {
    "version": "1.0",
    "model": "KNN",
    "distance_metric": "euclidean",
    "rejection_method": "nearest_neighbor_distance",
    "maximum_distance": selected_threshold,
    "minimum_correct_retention": MIN_CORRECT_RETENTION,
    "minimum_coverage": MIN_COVERAGE,
    "calibration_samples": len(predictions),
    "accepted_samples": int(
        selected["accepted_samples"]
    ),
    "rejected_samples": int(
        selected["rejected_samples"]
    ),
    "accepted_accuracy": float(
        selected["accepted_accuracy"]
    ),
    "coverage": float(
        selected["coverage"]
    ),
    "correct_retention": float(
        selected["correct_retention"]
    ),
    "unknown_sign_validation_completed": False,
    "live_webcam_validation_completed": False,
    "independent_threshold_validation": False,
    "provisional_threshold": True
}

with open(
    OUTPUT_DIR / "rejection_config.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(configuration, file, indent=4)


# Save predictions with rejection decisions
predictions["accepted"] = (
    distances <= selected_threshold
)

predictions["final_prediction"] = np.where(
    predictions["accepted"],
    predictions["predicted_sign"],
    "uncertain"
)

predictions.to_csv(
    OUTPUT_DIR / "predictions_with_rejection.csv",
    index=False
)


# Graph 1: correct and incorrect distances
fig, ax = plt.subplots(figsize=(10, 5))

ax.scatter(
    distances[correct],
    np.ones(correct.sum()),
    color="#16A34A",
    s=70,
    alpha=0.8,
    label="Correct predictions"
)

ax.scatter(
    distances[~correct],
    np.zeros((~correct).sum()),
    color="#DC2626",
    s=70,
    alpha=0.8,
    label="Incorrect predictions"
)

ax.axvline(
    selected_threshold,
    color="#4258D6",
    linestyle="--",
    linewidth=2,
    label="Provisional threshold"
)

ax.set_yticks(
    [0, 1],
    ["Incorrect", "Correct"]
)

ax.set_ylim(-0.5, 1.5)

ax.set_xlabel("Nearest-neighbor distance")

ax.set_title(
    "CueIn - KNN Prediction Distance Analysis"
)

ax.legend()

ax.grid(axis="x", alpha=0.2)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "prediction_distances.png",
    dpi=200,
    bbox_inches="tight"
)

plt.close(fig)


# Graph 2: accuracy versus coverage
fig, ax = plt.subplots(figsize=(9, 6))

valid = threshold_df[
    threshold_df["accepted_samples"] > 0
]

ax.plot(
    valid["coverage"] * 100,
    valid["accepted_accuracy"] * 100,
    marker="o",
    color="#4258D6"
)

ax.scatter(
    selected["coverage"] * 100,
    selected["accepted_accuracy"] * 100,
    color="#DC2626",
    s=100,
    label="Selected provisional threshold",
    zorder=5
)

ax.set_xlabel("Accepted samples / coverage (%)")

ax.set_ylabel("Accuracy among accepted samples (%)")

ax.set_title(
    "CueIn - Recognition Accuracy vs Coverage"
)

ax.set_xlim(0, 105)

ax.set_ylim(0, 105)

ax.grid(alpha=0.2)

ax.legend()

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "accuracy_coverage_tradeoff.png",
    dpi=200,
    bbox_inches="tight"
)

plt.close(fig)


# Final summary
print("\n" + "=" * 65)
print("KNN UNCERTAINTY ANALYSIS SUMMARY")
print("=" * 65)

print(f"\nTotal samples: {len(predictions)}")

print(
    f"Original accuracy: "
    f"{correct.mean() * 100:.2f}%"
)

print(
    f"Selected distance threshold: "
    f"{selected_threshold:.6f}"
)

print(
    f"Accepted samples: "
    f"{int(selected['accepted_samples'])}"
)

print(
    f"Rejected samples: "
    f"{int(selected['rejected_samples'])}"
)

print(
    f"Accepted correct predictions: "
    f"{int(selected['accepted_correct'])}"
)

print(
    f"Accepted incorrect predictions: "
    f"{int(selected['accepted_incorrect'])}"
)

print(
    f"Rejected correct predictions: "
    f"{int(selected['rejected_correct'])}"
)

print(
    f"Rejected incorrect predictions: "
    f"{int(selected['rejected_incorrect'])}"
)

print(
    f"Accuracy among accepted predictions: "
    f"{selected['accepted_accuracy'] * 100:.2f}%"
)

print(
    f"Coverage: "
    f"{selected['coverage'] * 100:.2f}%"
)

print(
    f"Correct prediction retention: "
    f"{selected['correct_retention'] * 100:.2f}%"
)

print(
    f"Incorrect prediction rejection: "
    f"{selected['incorrect_rejection'] * 100:.2f}%"
)

print("\nREJECTION STATUS")

print("Provisional threshold selected: YES")

print("Unknown-sign validation: NOT COMPLETED")

print("Independent validation: NOT COMPLETED")

print("Live webcam validation: NOT COMPLETED")

print(f"\nResults saved to: {OUTPUT_DIR}")

print("\nKNN UNCERTAINTY ANALYSIS COMPLETED")
