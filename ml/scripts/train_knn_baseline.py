
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.neighbors import KNeighborsClassifier

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    precision_score,
    recall_score,
    f1_score
)


# =====================================================
# PROJECT PATHS
# =====================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

TRAINING_DIR = PROJECT_ROOT / "data" / "training"

EVALUATION_DIR = (
    PROJECT_ROOT / "ml" / "evaluation" / "knn"
)

MODEL_DIR = PROJECT_ROOT / "ml" / "models" / "knn"

EVALUATION_DIR.mkdir(
    parents=True,
    exist_ok=True
)

MODEL_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# =====================================================
# CONFIGURATION
# =====================================================

N_NEIGHBORS = 1

TARGET_FRAMES = 32

FEATURE_COUNT = 106

FLATTENED_FEATURE_COUNT = (
    TARGET_FRAMES * FEATURE_COUNT
)

RANDOM_STATE = 42


# =====================================================
# LOAD TRAINING DATASET
# =====================================================

print("=" * 65)
print("CUEIN - KNN ASL RECOGNITION BASELINE")
print("=" * 65)

dataset_path = (
    TRAINING_DIR / "cuein_dataset.npz"
)

with np.load(
    dataset_path,
    allow_pickle=False
) as data:

    X = data["X"].astype(np.float32)

    y = data["y"].astype(np.int64)

    signer_ids = data["signer_ids"].astype(str)

    video_ids = data["video_ids"].astype(str)

    class_names = data["class_names"].astype(str)


with open(
    TRAINING_DIR / "evaluation_folds.json",
    "r",
    encoding="utf-8"
) as file:

    folds = json.load(file)


with open(
    TRAINING_DIR / "label_map.json",
    "r",
    encoding="utf-8"
) as file:

    label_map = json.load(file)


# =====================================================
# VALIDATE DATASET
# =====================================================

if X.ndim != 3:

    raise ValueError(
        "Dataset must contain three dimensions"
    )

if X.shape[1:] != (
    TARGET_FRAMES,
    FEATURE_COUNT
):

    raise ValueError(
        f"Unexpected input shape: {X.shape}"
    )

if not np.isfinite(X).all():

    raise ValueError(
        "Dataset contains invalid numerical values"
    )

if not (
    len(X)
    == len(y)
    == len(signer_ids)
    == len(video_ids)
):

    raise ValueError(
        "Dataset metadata length mismatch"
    )

if len(np.unique(video_ids)) != len(video_ids):

    raise ValueError(
        "Duplicate video IDs detected"
    )

if not np.isin(
    X[:, :, 96:106],
    [0, 1]
).all():

    raise ValueError(
        "Invalid landmark masks"
    )

expected_labels = np.arange(
    len(class_names)
)

if not np.array_equal(
    np.unique(y),
    expected_labels
):

    raise ValueError(
        "Missing or invalid class labels"
    )

for index, name in enumerate(class_names):

    if label_map.get(name) != index:

        raise ValueError(
            "Class label mapping mismatch"
        )


# =====================================================
# FLATTEN SEQUENCES
# =====================================================

X_flat = X.reshape(
    len(X),
    FLATTENED_FEATURE_COUNT
)

print("\nDATASET INFORMATION")

print(f"Original dataset shape: {X.shape}")

print(f"Flattened dataset shape: {X_flat.shape}")

print(f"Number of samples: {len(X)}")

print(
    f"Unique signers: "
    f"{len(np.unique(signer_ids))}"
)

print(f"Number of classes: {len(class_names)}")

print(f"Evaluation folds: {len(folds)}")

print(f"KNN neighbors: {N_NEIGHBORS}")

print("\nCLASS DISTRIBUTION")

for label, name in enumerate(class_names):

    print(
        f"{name.upper()}: "
        f"{int((y == label).sum())} samples"
    )


# =====================================================
# CREATE KNN MODEL
# =====================================================

def create_model():

    return KNeighborsClassifier(
        n_neighbors=N_NEIGHBORS,
        weights="uniform",
        metric="euclidean",
        algorithm="brute",
        n_jobs=1
    )


# =====================================================
# SIGNER-INDEPENDENT CROSS-VALIDATION
# =====================================================

all_predictions = np.full(
    len(y),
    -1,
    dtype=np.int64
)

test_counts = np.zeros(
    len(y),
    dtype=np.int64
)

fold_results = []

prediction_results = []

print("\n" + "=" * 65)
print("LEAVE-ONE-SIGNER-OUT EVALUATION")
print("=" * 65)


for fold in folds:

    fold_number = fold["fold"]

    held_out_signer = str(
        fold["held_out_signer"]
    )

    train_indices = np.asarray(
        fold["train_indices"],
        dtype=np.int64
    )

    test_indices = np.asarray(
        fold["test_indices"],
        dtype=np.int64
    )

    # Validate fold indices
    for indices in [
        train_indices,
        test_indices
    ]:

        if len(indices) == 0:

            raise ValueError(
                "Empty training or testing fold"
            )

        if (
            np.any(indices < 0)
            or np.any(indices >= len(X))
        ):

            raise ValueError(
                "Fold index out of bounds"
            )

        if len(np.unique(indices)) != len(indices):

            raise ValueError(
                "Duplicate sample indices in fold"
            )

    if np.intersect1d(
        train_indices,
        test_indices
    ).size:

        raise ValueError(
            "Training and testing samples overlap"
        )

    combined_indices = np.concatenate([
        train_indices,
        test_indices
    ])

    if not np.array_equal(
        np.sort(combined_indices),
        np.arange(len(X))
    ):

        raise ValueError(
            "Fold does not partition the dataset"
        )

    train_signers = set(
        signer_ids[train_indices]
    )

    test_signers = set(
        signer_ids[test_indices]
    )

    if train_signers & test_signers:

        raise ValueError(
            f"Signer leakage in fold {fold_number}"
        )

    if test_signers != {held_out_signer}:

        raise ValueError(
            "Incorrect held-out signer"
        )

    if not np.array_equal(
        np.unique(y[train_indices]),
        expected_labels
    ):

        raise ValueError(
            f"Missing training class in fold "
            f"{fold_number}"
        )

    # Prepare training and testing arrays
    X_train = X_flat[train_indices]

    X_test = X_flat[test_indices]

    y_train = y[train_indices]

    y_test = y[test_indices]

    # Train a new independent model
    model = create_model()

    model.fit(
        X_train,
        y_train
    )

    # Predict unseen signer samples
    predictions = model.predict(
        X_test
    )

    # Obtain nearest-neighbor distances
    distances, neighbors = model.kneighbors(
        X_test,
        n_neighbors=1,
        return_distance=True
    )

    # Save out-of-fold predictions
    all_predictions[test_indices] = (
        predictions
    )

    test_counts[test_indices] += 1

    fold_accuracy = accuracy_score(
        y_test,
        predictions
    )

    correct_count = int(
        (y_test == predictions).sum()
    )

    fold_results.append({
        "fold": fold_number,
        "held_out_signer": held_out_signer,
        "training_samples": len(train_indices),
        "testing_samples": len(test_indices),
        "correct_predictions": correct_count,
        "accuracy": float(fold_accuracy),
        "signer_overlap": 0
    })

    print(
        f"\nFold {fold_number} | "
        f"Held-out signer: {held_out_signer}"
    )

    print(
        f"Training samples: {len(train_indices)}"
    )

    print(
        f"Testing samples: {len(test_indices)}"
    )

    print(
        f"Correct predictions: "
        f"{correct_count}/{len(test_indices)}"
    )

    print(
        f"Fold accuracy: "
        f"{fold_accuracy * 100:.2f}%"
    )

    for local_index, sample_index in enumerate(
        test_indices
    ):

        actual_label = int(
            y[sample_index]
        )

        predicted_label = int(
            predictions[local_index]
        )

        neighbor_local_index = int(
            neighbors[local_index, 0]
        )

        neighbor_sample_index = int(
            train_indices[neighbor_local_index]
        )

        correct = (
            actual_label == predicted_label
        )

        prediction_results.append({
            "fold": fold_number,
            "sample_index": int(sample_index),
            "video_id": video_ids[sample_index],
            "signer_id": signer_ids[sample_index],
            "actual_label": actual_label,
            "actual_sign": class_names[actual_label],
            "predicted_label": predicted_label,
            "predicted_sign":
                class_names[predicted_label],
            "correct": bool(correct),
            "nearest_neighbor_distance":
                float(distances[local_index, 0]),
            "nearest_neighbor_video_id":
                video_ids[neighbor_sample_index],
            "nearest_neighbor_signer_id":
                signer_ids[neighbor_sample_index]
        })

        result = (
            "CORRECT"
            if correct
            else "INCORRECT"
        )

        print(
            f"  Video {video_ids[sample_index]} | "
            f"Actual: {class_names[actual_label].upper()} | "
            f"Predicted: "
            f"{class_names[predicted_label].upper()} | "
            f"{result}"
        )


# =====================================================
# VERIFY CROSS-VALIDATION COMPLETENESS
# =====================================================

if not np.all(test_counts == 1):

    raise ValueError(
        "Every sample must be tested exactly once"
    )

if np.any(all_predictions == -1):

    raise ValueError(
        "Missing out-of-fold predictions"
    )


# =====================================================
# CALCULATE OVERALL METRICS
# =====================================================

accuracy = accuracy_score(
    y,
    all_predictions
)

balanced_accuracy = balanced_accuracy_score(
    y,
    all_predictions
)

macro_precision = precision_score(
    y,
    all_predictions,
    labels=expected_labels,
    average="macro",
    zero_division=0
)

macro_recall = recall_score(
    y,
    all_predictions,
    labels=expected_labels,
    average="macro",
    zero_division=0
)

macro_f1 = f1_score(
    y,
    all_predictions,
    labels=expected_labels,
    average="macro",
    zero_division=0
)

weighted_f1 = f1_score(
    y,
    all_predictions,
    labels=expected_labels,
    average="weighted",
    zero_division=0
)

correct_predictions = int(
    (y == all_predictions).sum()
)

majority_class_baseline = float(
    np.bincount(y).max() / len(y)
)

uniform_chance_baseline = (
    1 / len(class_names)
)

fold_df = pd.DataFrame(
    fold_results
)

prediction_df = pd.DataFrame(
    prediction_results
).sort_values(
    "sample_index"
)

mean_fold_accuracy = float(
    fold_df["accuracy"].mean()
)


# =====================================================
# CLASSIFICATION REPORT
# =====================================================

report_text = classification_report(
    y,
    all_predictions,
    labels=expected_labels,
    target_names=class_names.tolist(),
    zero_division=0,
    digits=4
)

report_dict = classification_report(
    y,
    all_predictions,
    labels=expected_labels,
    target_names=class_names.tolist(),
    zero_division=0,
    output_dict=True
)

print("\n" + "=" * 65)
print("CLASSIFICATION REPORT")
print("=" * 65)

print(report_text)


# =====================================================
# CONFUSION MATRIX
# =====================================================

matrix = confusion_matrix(
    y,
    all_predictions,
    labels=expected_labels
)

matrix_df = pd.DataFrame(
    matrix,
    index=class_names,
    columns=class_names
)

matrix_df.index.name = "actual"

matrix_df.columns.name = "predicted"

print("\nCONFUSION MATRIX")

print(matrix_df.to_string())

fig, ax = plt.subplots(
    figsize=(9, 7)
)

display = ConfusionMatrixDisplay(
    confusion_matrix=matrix,
    display_labels=[
        name.title()
        for name in class_names
    ]
)

display.plot(
    ax=ax,
    cmap="Blues",
    colorbar=True,
    values_format="d"
)

ax.set_title(
    "CueIn - KNN Recognition Confusion Matrix\n"
    "Leave-One-Signer-Out Evaluation"
)

plt.tight_layout()

plt.savefig(
    EVALUATION_DIR / "confusion_matrix.png",
    dpi=200,
    bbox_inches="tight"
)

plt.close(fig)


# =====================================================
# PER-CLASS PERFORMANCE GRAPH
# =====================================================

class_metrics = []

for label, name in enumerate(class_names):

    total = int(
        (y == label).sum()
    )

    correct = int(
        (
            (y == label)
            & (all_predictions == label)
        ).sum()
    )

    class_metrics.append({
        "sign": name,
        "samples": total,
        "correct_predictions": correct,
        "recall": correct / total,
        "precision":
            report_dict[name]["precision"],
        "f1_score":
            report_dict[name]["f1-score"]
    })

class_df = pd.DataFrame(
    class_metrics
)

fig, ax = plt.subplots(
    figsize=(9, 5)
)

bars = ax.bar(
    [
        name.title()
        for name in class_names
    ],
    class_df["recall"] * 100,
    color="#4258D6"
)

ax.set_ylim(0, 115)

ax.set_ylabel("Correct recognition (%)")

ax.set_title(
    "CueIn - KNN Recognition by Sign"
)

ax.grid(
    axis="y",
    alpha=0.2
)

for bar, row in zip(
    bars,
    class_metrics
):

    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 2,
        f"{row['recall'] * 100:.1f}%\n"
        f"({row['correct_predictions']}/"
        f"{row['samples']})",
        ha="center",
        va="bottom"
    )

plt.tight_layout()

plt.savefig(
    EVALUATION_DIR / "per_class_performance.png",
    dpi=200,
    bbox_inches="tight"
)

plt.close(fig)


# =====================================================
# SAVE EVALUATION REPORTS
# =====================================================

fold_df.to_csv(
    EVALUATION_DIR / "fold_results.csv",
    index=False
)

prediction_df.to_csv(
    EVALUATION_DIR / "predictions.csv",
    index=False
)

class_df.to_csv(
    EVALUATION_DIR / "class_performance.csv",
    index=False
)

matrix_df.to_csv(
    EVALUATION_DIR / "confusion_matrix.csv"
)

pd.DataFrame(
    report_dict
).transpose().to_csv(
    EVALUATION_DIR / "classification_report.csv"
)

with open(
    EVALUATION_DIR / "classification_report.txt",
    "w",
    encoding="utf-8"
) as file:

    file.write(report_text)


metrics = {
    "model": "K-Nearest Neighbors",
    "n_neighbors": N_NEIGHBORS,
    "distance_metric": "euclidean",
    "evaluation_method": "Leave-One-Signer-Out",
    "samples": len(X),
    "unique_signers":
        len(np.unique(signer_ids)),
    "classes": len(class_names),
    "folds": len(folds),
    "correct_predictions": correct_predictions,
    "incorrect_predictions":
        len(y) - correct_predictions,
    "accuracy": float(accuracy),
    "balanced_accuracy": float(balanced_accuracy),
    "macro_precision": float(macro_precision),
    "macro_recall": float(macro_recall),
    "macro_f1": float(macro_f1),
    "weighted_f1": float(weighted_f1),
    "mean_fold_accuracy": mean_fold_accuracy,
    "uniform_chance_baseline":
        uniform_chance_baseline,
    "majority_class_baseline":
        majority_class_baseline,
    "signer_overlap": 0,
    "independent_final_test_set": False,
    "experimental_baseline": True
}

with open(
    EVALUATION_DIR / "evaluation_metrics.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        metrics,
        file,
        indent=4
    )


# =====================================================
# TRAIN FINAL PROTOTYPE MODEL
# =====================================================

print("\n" + "=" * 65)
print("TRAINING FINAL PROTOTYPE MODEL")
print("=" * 65)

# Cross-validation is finished.
# Train a separate prototype using all approved samples.

final_model = create_model()

final_model.fit(
    X_flat,
    y
)

model_path = (
    MODEL_DIR / "cuein_knn_model.joblib"
)

joblib.dump(
    final_model,
    model_path
)

# Verify the saved model can be loaded
loaded_model = joblib.load(
    model_path
)

if loaded_model.n_features_in_ != (
    FLATTENED_FEATURE_COUNT
):

    raise ValueError(
        "Saved model feature count mismatch"
    )

# Serialization smoke test only.
# This is NOT independent model evaluation.

original_prediction = final_model.predict(
    X_flat[:1]
)

loaded_prediction = loaded_model.predict(
    X_flat[:1]
)

if not np.array_equal(
    original_prediction,
    loaded_prediction
):

    raise ValueError(
        "Saved model prediction mismatch"
    )

model_config = {
    "version": "1.0",
    "model_type": "KNeighborsClassifier",
    "model_name": "CueIn KNN Experimental Baseline",
    "n_neighbors": N_NEIGHBORS,
    "distance_metric": "euclidean",
    "frames_per_sequence": TARGET_FRAMES,
    "features_per_frame": FEATURE_COUNT,
    "flattened_feature_count":
        FLATTENED_FEATURE_COUNT,
    "input_shape": [
        TARGET_FRAMES,
        FEATURE_COUNT
    ],
    "flatten_order": "C",
    "class_names": class_names.tolist(),
    "label_map": label_map,
    "training_samples": len(X),
    "training_signers":
        len(np.unique(signer_ids)),
    "spatial_normalization_version": "1.0",
    "temporal_normalization_version": "1.0",
    "uncertainty_rejection_enabled": False,
    "probability_calibrated": False,
    "experimental_only": True
}

with open(
    MODEL_DIR / "model_config.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        model_config,
        file,
        indent=4
    )

print("Prototype model trained successfully.")

print("Model serialization check passed.")

print(f"Model saved to: {model_path}")


# =====================================================
# FINAL SUMMARY
# =====================================================

print("\n" + "=" * 65)
print("KNN BASELINE TRAINING SUMMARY")
print("=" * 65)

print(f"\nTotal samples: {len(X)}")

print(
    f"Unique signers: "
    f"{len(np.unique(signer_ids))}"
)

print(f"Number of classes: {len(class_names)}")

print(f"Evaluation folds: {len(folds)}")

print(f"KNN neighbors: {N_NEIGHBORS}")

print("Signer overlap: 0")

print(
    f"Correct predictions: "
    f"{correct_predictions}/{len(y)}"
)

print(
    f"Incorrect predictions: "
    f"{len(y) - correct_predictions}"
)

print(
    f"Overall accuracy: "
    f"{accuracy * 100:.2f}%"
)

print(
    f"Balanced accuracy: "
    f"{balanced_accuracy * 100:.2f}%"
)

print(
    f"Macro precision: "
    f"{macro_precision * 100:.2f}%"
)

print(
    f"Macro recall: "
    f"{macro_recall * 100:.2f}%"
)

print(
    f"Macro F1-score: "
    f"{macro_f1 * 100:.2f}%"
)

print(
    f"Weighted F1-score: "
    f"{weighted_f1 * 100:.2f}%"
)

print(
    f"Mean signer-fold accuracy: "
    f"{mean_fold_accuracy * 100:.2f}%"
)

print(
    f"Uniform chance baseline: "
    f"{uniform_chance_baseline * 100:.2f}%"
)

print(
    f"Majority class baseline: "
    f"{majority_class_baseline * 100:.2f}%"
)

print("\nPER-CLASS PERFORMANCE")

print(
    class_df.round(4).to_string(
        index=False
    )
)

print("\nCONFUSION MATRIX")

print(matrix_df.to_string())

print("\nFINAL MODEL STATUS")

print("Model trained: YES")

print("Model saved: YES")

print("Model loading verified: YES")

print("Frontend connected: NO")

print("Uncertainty rejection: NOT IMPLEMENTED")

print(f"\nEvaluation results: {EVALUATION_DIR}")

print(f"Saved model: {model_path}")

print("\nKNN BASELINE TRAINING COMPLETED")
