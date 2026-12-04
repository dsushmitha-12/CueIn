
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import LeaveOneGroupOut


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

TRAINING_DIR = PROJECT_ROOT / "data" / "training"

TRAINING_DIR.mkdir(parents=True, exist_ok=True)


# Configuration
TARGET_FRAMES = 32

FEATURE_COUNT = 106

CLASS_NAMES = [
    "hello",
    "thank you",
    "please",
    "yes",
    "no"
]

LABEL_MAP = {
    name: index
    for index, name in enumerate(CLASS_NAMES)
}


# Load preprocessing reports
temporal = pd.read_csv(
    PROCESSED_DIR / "temporal_normalization_report.csv",
    dtype={"video_id": str, "signer_id": str}
)

audit = pd.read_csv(
    PROCESSED_DIR / "final_sequence_audit.csv",
    dtype={"video_id": str, "signer_id": str}
)

review_path = (
    PROCESSED_DIR / "final_sequence_review.csv"
)

if not review_path.exists():

    raise SystemExit(
        "Manual review report is missing. "
        "Complete the final visual review first."
    )

review = pd.read_csv(
    review_path,
    dtype={"video_id": str, "signer_id": str}
)


# Validate report identifiers
for name, report in [
    ("Temporal report", temporal),
    ("Audit report", audit),
    ("Manual review report", review)
]:

    if report["video_id"].duplicated().any():

        raise ValueError(
            f"{name} contains duplicate video IDs"
        )

    if report["video_id"].isna().any():

        raise ValueError(
            f"{name} contains missing video IDs"
        )


# Combine preprocessing and verification results
dataset = temporal.merge(
    audit[
        ["video_id", "audit_status"]
    ],
    on="video_id",
    how="left",
    validate="one_to_one"
)

dataset = dataset.merge(
    review[
        ["video_id", "visual_review_status"]
    ],
    on="video_id",
    how="left",
    validate="one_to_one"
)


# Identify eligible sequences
dataset["eligible"] = (
    dataset["status"].isin(
        ["normalized", "review_required"]
    )
    & (dataset["audit_status"] == "passed")
    & (dataset["visual_review_status"] == "approved")
    & dataset["gloss"].isin(CLASS_NAMES)
)


print("=" * 65)
print("CUEIN - TRAINING DATASET PREPARATION")
print("=" * 65)

print(f"\nAvailable sequences: {len(dataset)}")

print(
    f"Approved sequences: "
    f"{int(dataset['eligible'].sum())}"
)


# Report excluded sequences
excluded = dataset[
    ~dataset["eligible"]
].copy()

excluded.to_csv(
    PROCESSED_DIR / "training_excluded_sequences.csv",
    index=False
)

if not excluded.empty:

    print("\nEXCLUDED SEQUENCES")

    print(
        excluded[
            [
                "gloss",
                "video_id",
                "audit_status",
                "visual_review_status"
            ]
        ].to_string(index=False)
    )


# Retain eligible samples
eligible = dataset[
    dataset["eligible"]
].copy()

eligible = eligible.sort_values(
    ["gloss", "video_id"]
).reset_index(drop=True)

if eligible.empty:

    raise SystemExit(
        "No approved sequences are available."
    )

if eligible["signer_id"].isna().any():

    raise ValueError(
        "Missing signer identifiers"
    )


# Load approved feature arrays
feature_arrays = []

labels = []

signer_ids = []

video_ids = []

manifest_rows = []


for index, row in eligible.iterrows():

    input_path = (
        PROJECT_ROOT / row["temporal_path"]
    )

    with np.load(
        input_path,
        allow_pickle=False
    ) as data:

        features = data[
            "features"
        ].astype(np.float32)

        # Validate metadata
        for key in [
            "gloss",
            "video_id",
            "signer_id"
        ]:

            if str(data[key].item()) != str(row[key]):

                raise ValueError(
                    f"Metadata mismatch for "
                    f"{row['video_id']}: {key}"
                )

    # Validate model input
    if features.shape != (
        TARGET_FRAMES,
        FEATURE_COUNT
    ):

        raise ValueError(
            f"Invalid shape for "
            f"{row['video_id']}: {features.shape}"
        )

    if not np.isfinite(features).all():

        raise ValueError(
            f"Invalid values in {row['video_id']}"
        )

    if not np.isin(
        features[:, 96:106],
        [0, 1]
    ).all():

        raise ValueError(
            f"Invalid masks in {row['video_id']}"
        )

    label = LABEL_MAP[row["gloss"]]

    feature_arrays.append(features)

    labels.append(label)

    signer_ids.append(str(row["signer_id"]))

    video_ids.append(str(row["video_id"]))

    manifest_rows.append({
        "sample_index": index,
        "gloss": row["gloss"],
        "label": label,
        "video_id": row["video_id"],
        "signer_id": row["signer_id"],
        "original_split": row["original_split"],
        "source_status": row["status"],
        "visual_review_status":
            row["visual_review_status"],
        "temporal_path": row["temporal_path"]
    })


# Combine samples into machine learning arrays
X = np.stack(
    feature_arrays,
    axis=0
).astype(np.float32)

y = np.asarray(
    labels,
    dtype=np.int64
)

groups = np.asarray(
    signer_ids,
    dtype=str
)

ids = np.asarray(
    video_ids,
    dtype=str
)

manifest = pd.DataFrame(
    manifest_rows
)


# Validate combined dataset
if len(np.unique(ids)) != len(ids):

    raise ValueError(
        "Duplicate video IDs in training dataset"
    )

if len(np.unique(groups)) < 2:

    raise ValueError(
        "At least two signers are required"
    )

expected_labels = set(
    LABEL_MAP.values()
)

available_labels = set(
    y.tolist()
)

missing_labels = (
    expected_labels - available_labels
)

if missing_labels:

    missing_classes = [
        CLASS_NAMES[label]
        for label in sorted(missing_labels)
    ]

    raise SystemExit(
        f"Missing required classes: {missing_classes}"
    )


# Display dataset summary
print("\nDATASET DIMENSIONS")

print(f"X shape: {X.shape}")

print(f"y shape: {y.shape}")

print(f"Number of samples: {len(X)}")

print(
    f"Unique signers: "
    f"{len(np.unique(groups))}"
)

print(
    f"Number of classes: "
    f"{len(np.unique(y))}"
)

print("\nCLASS LABEL MAPPING")

for name, label in LABEL_MAP.items():

    print(f"{label}: {name.upper()}")


# Class and signer distribution
distribution = (
    manifest.groupby("gloss")
    .agg(
        samples=("video_id", "count"),
        unique_signers=("signer_id", "nunique")
    )
    .reindex(CLASS_NAMES)
)

print("\nCLASS DISTRIBUTION")

print(distribution.to_string())

distribution.to_csv(
    PROCESSED_DIR / "training_class_distribution.csv"
)

print("\nSIGNER DISTRIBUTION")

print(
    pd.crosstab(
        manifest["signer_id"],
        manifest["gloss"]
    ).to_string()
)


# Create signer-independent folds
logo = LeaveOneGroupOut()

folds = []

fold_report = []

assignment_rows = []

test_counts = np.zeros(
    len(X),
    dtype=np.int64
)


for fold_number, (
    train_indices,
    test_indices
) in enumerate(
    logo.split(X, y, groups),
    start=1
):

    train_signers = set(
        groups[train_indices].tolist()
    )

    test_signers = set(
        groups[test_indices].tolist()
    )

    signer_overlap = (
        train_signers & test_signers
    )

    train_videos = set(
        ids[train_indices].tolist()
    )

    test_videos = set(
        ids[test_indices].tolist()
    )

    video_overlap = (
        train_videos & test_videos
    )

    if signer_overlap:

        raise ValueError(
            f"Signer leakage in fold {fold_number}"
        )

    if video_overlap:

        raise ValueError(
            f"Video leakage in fold {fold_number}"
        )

    if len(test_signers) != 1:

        raise ValueError(
            "Invalid leave-one-signer-out fold"
        )

    train_classes = set(
        y[train_indices].tolist()
    )

    test_classes = set(
        y[test_indices].tolist()
    )

    missing_train_classes = (
        expected_labels - train_classes
    )

    missing_test_classes = (
        expected_labels - test_classes
    )

    held_out_signer = next(
        iter(test_signers)
    )

    train_complete = (
        len(missing_train_classes) == 0
    )

    test_counts[test_indices] += 1

    folds.append({
        "fold": fold_number,
        "held_out_signer": held_out_signer,
        "train_indices":
            train_indices.tolist(),
        "test_indices":
            test_indices.tolist(),
        "train_signers":
            sorted(train_signers),
        "test_signers":
            sorted(test_signers),
        "all_classes_in_training":
            train_complete,
        "missing_training_classes": [
            CLASS_NAMES[label]
            for label in sorted(
                missing_train_classes
            )
        ]
    })

    fold_report.append({
        "fold": fold_number,
        "held_out_signer": held_out_signer,
        "training_samples": len(train_indices),
        "testing_samples": len(test_indices),
        "training_signers": len(train_signers),
        "testing_signers": len(test_signers),
        "training_classes": len(train_classes),
        "testing_classes": len(test_classes),
        "signer_overlap": len(signer_overlap),
        "video_overlap": len(video_overlap),
        "all_classes_in_training": train_complete,
        "missing_training_classes": "; ".join(
            CLASS_NAMES[label]
            for label in sorted(
                missing_train_classes
            )
        ),
        "missing_testing_classes": "; ".join(
            CLASS_NAMES[label]
            for label in sorted(
                missing_test_classes
            )
        )
    })

    for split_name, indices in [
        ("train", train_indices),
        ("test", test_indices)
    ]:

        for sample_index in indices:

            assignment_rows.append({
                "fold": fold_number,
                "sample_index": int(sample_index),
                "video_id": ids[sample_index],
                "signer_id": groups[sample_index],
                "gloss":
                    CLASS_NAMES[y[sample_index]],
                "split": split_name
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
        f"Training classes: "
        f"{len(train_classes)}/{len(CLASS_NAMES)}"
    )

    print(
        f"Testing classes: "
        f"{len(test_classes)}/{len(CLASS_NAMES)}"
    )

    print("Signer overlap: 0")

    print("Video overlap: 0")


# Confirm every sample is tested exactly once
if not np.all(test_counts == 1):

    raise ValueError(
        "Every sample must be tested exactly once"
    )


fold_summary = pd.DataFrame(
    fold_report
)

fold_summary.to_csv(
    PROCESSED_DIR / "signer_independent_folds.csv",
    index=False
)

pd.DataFrame(
    assignment_rows
).to_csv(
    PROCESSED_DIR / "fold_sample_assignments.csv",
    index=False
)

manifest.to_csv(
    TRAINING_DIR / "dataset_manifest.csv",
    index=False
)


# Save the combined machine learning dataset
np.savez_compressed(
    TRAINING_DIR / "cuein_dataset.npz",
    X=X,
    y=y,
    signer_ids=groups,
    video_ids=ids,
    class_names=np.asarray(
        CLASS_NAMES,
        dtype=str
    )
)


# Save class labels
with open(
    TRAINING_DIR / "label_map.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        LABEL_MAP,
        file,
        indent=4
    )


# Save evaluation folds
with open(
    TRAINING_DIR / "evaluation_folds.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        folds,
        file,
        indent=4
    )


# Save dataset configuration
configuration = {
    "version": "1.0",
    "dataset_type": "Experimental ASL baseline",
    "number_of_samples": len(X),
    "number_of_signers":
        len(np.unique(groups)),
    "number_of_classes": len(CLASS_NAMES),
    "frames_per_sample": TARGET_FRAMES,
    "features_per_frame": FEATURE_COUNT,
    "input_shape": [
        TARGET_FRAMES,
        FEATURE_COUNT
    ],
    "evaluation_method":
        "Leave-One-Signer-Out",
    "number_of_folds": len(folds),
    "manual_visual_approval_required": True,
    "automated_audit_required": True,
    "original_review_flags_retained": True,
    "signer_overlap_allowed": False,
    "video_overlap_allowed": False,
    "augmentation_applied": False,
    "independent_final_test_set_available": False
}

with open(
    TRAINING_DIR / "dataset_config.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        configuration,
        file,
        indent=4
    )


# Final summary
print("\n" + "=" * 65)
print("TRAINING DATASET PREPARATION SUMMARY")
print("=" * 65)

print(f"\nTotal available samples: {len(dataset)}")

print(f"Included samples: {len(X)}")

print(f"Excluded samples: {len(excluded)}")

print(f"Dataset shape: {X.shape}")

print(f"Label shape: {y.shape}")

print(
    f"Unique signers: "
    f"{len(np.unique(groups))}"
)

print(f"Number of classes: {len(CLASS_NAMES)}")

print(f"Evaluation folds: {len(folds)}")

print(
    f"Folds with signer overlap: "
    f"{(fold_summary['signer_overlap'] > 0).sum()}"
)

print(
    f"Folds with video overlap: "
    f"{(fold_summary['video_overlap'] > 0).sum()}"
)

print(
    f"Folds containing all training classes: "
    f"{fold_summary['all_classes_in_training'].sum()}"
    f"/{len(folds)}"
)

print(
    f"Samples tested exactly once: "
    f"{int((test_counts == 1).sum())}/{len(X)}"
)

print("\nCLASS DISTRIBUTION")

print(distribution.to_string())

print("\nFOLD SUMMARY")

print(
    fold_summary[
        [
            "fold",
            "held_out_signer",
            "training_samples",
            "testing_samples",
            "training_classes",
            "signer_overlap"
        ]
    ].to_string(index=False)
)

if not fold_summary[
    "all_classes_in_training"
].all():

    print(
        "\nWARNING: Some folds do not contain "
        "all five training classes. "
        "Review before model training."
    )

print(f"\nDataset saved to: {TRAINING_DIR}")

print("\nTRAINING DATASET PREPARATION COMPLETED")
