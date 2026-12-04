
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn

from sklearn.svm import SVC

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
    PROJECT_ROOT / "ml" / "evaluation" / "svm"
)

KNN_EVALUATION_DIR = (
    PROJECT_ROOT / "ml" / "evaluation" / "knn"
)

COMPARISON_DIR = (
    PROJECT_ROOT / "ml" / "evaluation" / "comparison"
)

MODEL_DIR = (
    PROJECT_ROOT / "ml" / "models" / "svm"
)

for directory in [
    EVALUATION_DIR,
    COMPARISON_DIR,
    MODEL_DIR
]:

    directory.mkdir(
        parents=True,
        exist_ok=True
    )


# =====================================================
# MODEL CONFIGURATION
# =====================================================

TARGET_FRAMES = 32

FEATURE_COUNT = 106

FLATTENED_FEATURE_COUNT = (
    TARGET_FRAMES * FEATURE_COUNT
)

KERNEL = "rbf"

C_VALUE = 1.0

GAMMA = "scale"


# =====================================================
# LOAD DATASET
# =====================================================

print("=" * 65)
print("CUEIN - SVM ASL RECOGNITION BASELINE")
print("=" * 65)

with np.load(
    TRAINING_DIR / "cuein_dataset.npz",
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

if X.ndim != 3 or X.shape[1:] != (
    TARGET_FRAMES,
    FEATURE_COUNT
):

    raise ValueError(
        f"Invalid dataset shape: {X.shape}"
    )

if not np.isfinite(X).all():

    raise ValueError(
        "Dataset contains invalid values"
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
        "Duplicate video IDs"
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
        "Invalid class labels"
    )

for index, name in enumerate(class_names):

    if label_map.get(name) != index:

        raise ValueError(
            "Label mapping mismatch"
        )


# =====================================================
# FLATTEN SEQUENCES
# =====================================================

X_flat = X.reshape(
    len(X),
    FLATTENED_FEATURE_COUNT
)

print("\nDATASET INFORMATION")

print(f"Original shape: {X.shape}")

print(f"Flattened shape: {X_flat.shape}")

print(f"Samples: {len(X)}")

print(
    f"Unique signers: "
    f"{len(np.unique(signer_ids))}"
)

print(f"Classes: {len(class_names)}")

print(f"Evaluation folds: {len(folds)}")

print("\nSVM CONFIGURATION")

print(f"Kernel: {KERNEL}")

print(f"C: {C_VALUE}")

print(f"Gamma: {GAMMA}")


# =====================================================
# CREATE MODEL
# =====================================================

def create_model():

    return SVC(
        kernel=KERNEL,
        C=C_VALUE,
        gamma=GAMMA,
        class_weight=None,
        probability=False,
        decision_function_shape="ovr"
    )


# =====================================================
# SIGNER-INDEPENDENT EVALUATION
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

    for indices in [
        train_indices,
        test_indices
    ]:

        if len(indices) == 0:

            raise ValueError(
                "Empty evaluation fold"
            )

        if (
            np.any(indices < 0)
            or np.any(indices >= len(X))
        ):

            raise ValueError(
                "Invalid fold indices"
            )

        if len(np.unique(indices)) != len(indices):

            raise ValueError(
                "Duplicate fold indices"
            )

    if np.intersect1d(
        train_indices,
        test_indices
    ).size:

        raise ValueError(
            "Sample leakage detected"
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
            "Fold does not partition dataset"
        )

    train_signers = set(
        signer_ids[train_indices]
    )

    test_signers = set(
        signer_ids[test_indices]
    )

    if train_signers & test_signers:

        raise ValueError(
            "Signer leakage detected"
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
            "Missing training classes"
        )

    X_train = X_flat[train_indices]

    X_test = X_flat[test_indices]

    y_train = y[train_indices]

    y_test = y[test_indices]

    # Train a separate SVM for this fold
    model = create_model()

    model.fit(
        X_train,
        y_train
    )

    predictions = model.predict(
        X_test
    )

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
        "signer_overlap": 0,
        "support_vectors": int(
            model.n_support_.sum()
        )
    })

    print(
        f"\nFold {fold_number} | "
        f"Held-out signer: {held_out_signer}"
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

        actual = int(
            y[sample_index]
        )

        predicted = int(
            predictions[local_index]
        )

        correct = actual == predicted

        prediction_results.append({
            "fold": fold_number,
            "sample_index": int(sample_index),
            "video_id": video_ids[sample_index],
            "signer_id": signer_ids[sample_index],
            "actual_label": actual,
            "actual_sign": class_names[actual],
            "predicted_label": predicted,
            "predicted_sign": class_names[predicted],
            "correct": bool(correct)
        })

        result = (
            "CORRECT"
            if correct
            else "INCORRECT"
        )

        print(
            f"  Video {video_ids[sample_index]} | "
            f"Actual: {class_names[actual].upper()} | "
            f"Predicted: "
            f"{class_names[predicted].upper()} | "
            f"{result}"
        )


# =====================================================
# VERIFY EVALUATION COMPLETENESS
# =====================================================

if not np.all(test_counts == 1):

    raise ValueError(
        "Every sample must be tested exactly once"
    )

if np.any(all_predictions == -1):

    raise ValueError(
        "Missing predictions"
    )


# =====================================================
# PERFORMANCE METRICS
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

fold_df = pd.DataFrame(
    fold_results
)

prediction_df = pd.DataFrame(
    prediction_results
).sort_values("sample_index")

mean_fold_accuracy = float(
    fold_df["accuracy"].mean()
)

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

print("\nCLASSIFICATION REPORT")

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
    "CueIn - SVM Recognition Confusion Matrix\n"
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
# PER-CLASS PERFORMANCE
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
    [name.title() for name in class_names],
    class_df["recall"] * 100,
    color="#4258D6"
)

ax.set_ylim(0, 115)

ax.set_ylabel(
    "Correct recognition (%)"
)

ax.set_title(
    "CueIn - SVM Recognition by Sign"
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
# SAVE EVALUATION RESULTS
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
    "model": "Support Vector Machine",
    "kernel": KERNEL,
    "C": C_VALUE,
    "gamma": GAMMA,
    "evaluation_method": "Leave-One-Signer-Out",
    "samples": len(X),
    "unique_signers": len(np.unique(signer_ids)),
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
        1 / len(class_names),
    "majority_class_baseline":
        float(np.bincount(y).max() / len(y)),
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
# TRAIN FINAL PROTOTYPE
# =====================================================

print("\nTRAINING FINAL SVM PROTOTYPE")

final_model = create_model()

final_model.fit(
    X_flat,
    y
)

model_path = (
    MODEL_DIR / "cuein_svm_model.joblib"
)

joblib.dump(
    final_model,
    model_path
)

# Serialization smoke test
loaded_model = joblib.load(
    model_path
)

if loaded_model.n_features_in_ != (
    FLATTENED_FEATURE_COUNT
):

    raise ValueError(
        "Saved model feature count mismatch"
    )

if not np.array_equal(
    final_model.predict(X_flat[:1]),
    loaded_model.predict(X_flat[:1])
):

    raise ValueError(
        "Saved model prediction mismatch"
    )

model_config = {
    "version": "1.0",
    "model_type": "SVC",
    "model_name": "CueIn SVM Experimental Baseline",
    "kernel": KERNEL,
    "C": C_VALUE,
    "gamma": GAMMA,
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
    "support_vectors":
        int(final_model.n_support_.sum()),
    "spatial_normalization_version": "1.0",
    "temporal_normalization_version": "1.0",
    "scikit_learn_version": sklearn.__version__,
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

print("SVM model trained successfully.")

print("Model loading verified.")


# =====================================================
# COMPARE KNN AND SVM
# =====================================================

knn_metrics_path = (
    KNN_EVALUATION_DIR / "evaluation_metrics.json"
)

knn_predictions_path = (
    KNN_EVALUATION_DIR / "predictions.csv"
)

if not knn_metrics_path.exists():

    raise FileNotFoundError(
        "KNN evaluation metrics are missing"
    )

with open(
    knn_metrics_path,
    "r",
    encoding="utf-8"
) as file:

    knn_metrics = json.load(file)

knn_predictions = pd.read_csv(
    knn_predictions_path,
    dtype={
        "video_id": str,
        "signer_id": str
    }
)

# Verify both models evaluated identical samples
comparison_predictions = (
    knn_predictions[
        [
            "video_id",
            "signer_id",
            "fold",
            "actual_sign",
            "predicted_sign",
            "correct"
        ]
    ].rename(columns={
        "predicted_sign": "knn_prediction",
        "correct": "knn_correct"
    }).merge(
        prediction_df[
            [
                "video_id",
                "signer_id",
                "fold",
                "actual_sign",
                "predicted_sign",
                "correct"
            ]
        ].rename(columns={
            "predicted_sign": "svm_prediction",
            "correct": "svm_correct"
        }),
        on=[
            "video_id",
            "signer_id",
            "fold",
            "actual_sign"
        ],
        how="inner",
        validate="one_to_one"
    )
)

if not (
    len(comparison_predictions)
    == len(knn_predictions)
    == len(prediction_df)
    == len(X)
):

    raise ValueError(
        "KNN and SVM evaluation samples differ"
    )

comparison_predictions.to_csv(
    COMPARISON_DIR / "prediction_comparison.csv",
    index=False
)


metric_names = [
    "accuracy",
    "balanced_accuracy",
    "macro_precision",
    "macro_recall",
    "macro_f1",
    "weighted_f1",
    "mean_fold_accuracy"
]

comparison_rows = []

for metric_name in metric_names:

    knn_value = float(
        knn_metrics[metric_name]
    )

    svm_value = float(
        metrics[metric_name]
    )

    comparison_rows.append({
        "metric": metric_name,
        "knn": knn_value,
        "svm": svm_value,
        "svm_minus_knn": svm_value - knn_value
    })

comparison_df = pd.DataFrame(
    comparison_rows
)

comparison_df.to_csv(
    COMPARISON_DIR / "model_comparison.csv",
    index=False
)


# =====================================================
# MODEL COMPARISON GRAPH
# =====================================================

graph_metrics = [
    "accuracy",
    "balanced_accuracy",
    "macro_f1",
    "weighted_f1"
]

graph_labels = [
    "Accuracy",
    "Balanced\nAccuracy",
    "Macro F1",
    "Weighted F1"
]

knn_values = [
    knn_metrics[name] * 100
    for name in graph_metrics
]

svm_values = [
    metrics[name] * 100
    for name in graph_metrics
]

positions = np.arange(
    len(graph_metrics)
)

width = 0.35

fig, ax = plt.subplots(
    figsize=(10, 6)
)

knn_bars = ax.bar(
    positions - width / 2,
    knn_values,
    width,
    label="KNN",
    color="#4258D6"
)

svm_bars = ax.bar(
    positions + width / 2,
    svm_values,
    width,
    label="SVM",
    color="#16A34A"
)

ax.set_xticks(
    positions,
    graph_labels
)

ax.set_ylim(0, 115)

ax.set_ylabel(
    "Performance (%)"
)

ax.set_title(
    "CueIn - KNN vs SVM Recognition Performance\n"
    "Identical Signer-Independent Evaluation Folds"
)

ax.legend()

ax.grid(
    axis="y",
    alpha=0.2
)

for bars in [
    knn_bars,
    svm_bars
]:

    for bar in bars:

        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 2,
            f"{bar.get_height():.1f}%",
            ha="center",
            va="bottom",
            fontsize=9
        )

plt.tight_layout()

plt.savefig(
    COMPARISON_DIR / "model_comparison.png",
    dpi=200,
    bbox_inches="tight"
)

plt.close(fig)


# =====================================================
# PER-CLASS MODEL COMPARISON
# =====================================================

knn_class_df = pd.read_csv(
    KNN_EVALUATION_DIR / "class_performance.csv"
)

class_comparison = knn_class_df[
    ["sign", "samples", "recall"]
].rename(columns={
    "recall": "knn_recall"
}).merge(
    class_df[
        ["sign", "samples", "recall"]
    ].rename(columns={
        "recall": "svm_recall"
    }),
    on=["sign", "samples"],
    validate="one_to_one"
)

if len(class_comparison) != len(class_names):

    raise ValueError(
        "Class comparison mismatch"
    )

class_comparison.to_csv(
    COMPARISON_DIR / "per_class_comparison.csv",
    index=False
)

positions = np.arange(
    len(class_comparison)
)

fig, ax = plt.subplots(
    figsize=(10, 6)
)

knn_bars = ax.bar(
    positions - width / 2,
    class_comparison["knn_recall"] * 100,
    width,
    label="KNN",
    color="#4258D6"
)

svm_bars = ax.bar(
    positions + width / 2,
    class_comparison["svm_recall"] * 100,
    width,
    label="SVM",
    color="#16A34A"
)

ax.set_xticks(
    positions,
    [
        name.title()
        for name in class_comparison["sign"]
    ]
)

ax.set_ylim(0, 115)

ax.set_ylabel(
    "Correct recognition (%)"
)

ax.set_title(
    "CueIn - KNN vs SVM Performance by Sign"
)

ax.legend()

ax.grid(
    axis="y",
    alpha=0.2
)

for bars in [
    knn_bars,
    svm_bars
]:

    for bar in bars:

        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 2,
            f"{bar.get_height():.1f}%",
            ha="center",
            va="bottom",
            fontsize=9
        )

plt.tight_layout()

plt.savefig(
    COMPARISON_DIR / "per_class_comparison.png",
    dpi=200,
    bbox_inches="tight"
)

plt.close(fig)


# =====================================================
# FINAL SUMMARY
# =====================================================

print("\n" + "=" * 65)
print("SVM BASELINE TRAINING SUMMARY")
print("=" * 65)

print(f"\nTotal samples: {len(X)}")

print(
    f"Unique signers: "
    f"{len(np.unique(signer_ids))}"
)

print(f"Number of classes: {len(class_names)}")

print(f"Evaluation folds: {len(folds)}")

print("Signer overlap: 0")

print(f"Kernel: {KERNEL}")

print(f"C: {C_VALUE}")

print(f"Gamma: {GAMMA}")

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

print("\nPER-CLASS PERFORMANCE")

print(
    class_df.round(4).to_string(
        index=False
    )
)

print("\nCONFUSION MATRIX")

print(matrix_df.to_string())

print("\n" + "=" * 65)
print("KNN VS SVM MODEL COMPARISON")
print("=" * 65)

comparison_display = comparison_df.copy()

for column in [
    "knn",
    "svm",
    "svm_minus_knn"
]:

    comparison_display[column] *= 100

print(
    comparison_display.round(2).to_string(
        index=False
    )
)

print("\nPER-CLASS COMPARISON")

print(
    class_comparison.round(4).to_string(
        index=False
    )
)

print("\nPREDICTION AGREEMENT")

both_correct = int(
    (
        comparison_predictions["knn_correct"]
        & comparison_predictions["svm_correct"]
    ).sum()
)

knn_only = int(
    (
        comparison_predictions["knn_correct"]
        & ~comparison_predictions["svm_correct"]
    ).sum()
)

svm_only = int(
    (
        ~comparison_predictions["knn_correct"]
        & comparison_predictions["svm_correct"]
    ).sum()
)

both_wrong = int(
    (
        ~comparison_predictions["knn_correct"]
        & ~comparison_predictions["svm_correct"]
    ).sum()
)

print(f"Both correct: {both_correct}")

print(f"Only KNN correct: {knn_only}")

print(f"Only SVM correct: {svm_only}")

print(f"Both incorrect: {both_wrong}")

print("\nFINAL MODEL STATUS")

print("SVM trained: YES")

print("SVM saved: YES")

print("Model loading verified: YES")

print("Frontend connected: NO")

print("Uncertainty rejection: NOT IMPLEMENTED")

print(f"\nSaved model: {model_path}")

print(f"SVM evaluation: {EVALUATION_DIR}")

print(f"Model comparison: {COMPARISON_DIR}")

print("\nSVM BASELINE TRAINING COMPLETED")
