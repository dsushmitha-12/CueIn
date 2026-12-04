
import json
from pathlib import Path

import numpy as np
import pandas as pd


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

TEMPORAL_DIR = PROJECT_ROOT / "data" / "temporal"

TEMPORAL_DIR.mkdir(parents=True, exist_ok=True)


# Configuration
FEATURE_COUNT = 106

TARGET_FRAMES = 32

MIN_HAND_COVERAGE = 0.70

MIN_SHOULDER_COVERAGE = 0.70


# Load spatial normalization report
report = pd.read_csv(
    PROCESSED_DIR / "spatial_normalization_report.csv",
    dtype={
        "video_id": str,
        "signer_id": str
    }
)

videos = report[
    report["status"].isin(
        ["normalized", "review_required"]
    )
].reset_index(drop=True)


# Identify surrounding source frames
def get_resampling_indices(
    timestamps,
    target_timestamps
):

    right_indices = np.searchsorted(
        timestamps,
        target_timestamps,
        side="left"
    )

    right_indices = np.clip(
        right_indices,
        0,
        len(timestamps) - 1
    )

    left_indices = np.maximum(
        right_indices - 1,
        0
    )

    # Handle exact timestamp matches
    exact_matches = np.isclose(
        timestamps[right_indices],
        target_timestamps,
        atol=1e-8,
        rtol=0
    )

    left_indices[exact_matches] = (
        right_indices[exact_matches]
    )

    left_times = timestamps[left_indices]

    right_times = timestamps[right_indices]

    intervals = right_times - left_times

    alpha = np.zeros(
        len(target_timestamps),
        dtype=np.float64
    )

    valid = intervals > 0

    alpha[valid] = (
        target_timestamps[valid]
        - left_times[valid]
    ) / intervals[valid]

    alpha = np.clip(alpha, 0, 1)

    nearest_indices = np.where(
        alpha <= 0.5,
        left_indices,
        right_indices
    )

    return (
        left_indices,
        right_indices,
        nearest_indices,
        alpha
    )


# Resample coordinates while respecting validity
def resample_coordinates(
    coordinates,
    validity,
    left_indices,
    right_indices,
    nearest_indices,
    alpha
):

    output = np.zeros(
        (len(alpha), coordinates.shape[1]),
        dtype=np.float32
    )

    output_validity = validity[
        nearest_indices
    ].copy()

    for index in range(len(alpha)):

        left = left_indices[index]

        right = right_indices[index]

        nearest = nearest_indices[index]

        # Preserve missing landmarks
        if not output_validity[index]:

            continue

        # Interpolate only when both surrounding
        # observations contain valid coordinates
        if validity[left] and validity[right]:

            weight = alpha[index]

            output[index] = (
                (1 - weight) * coordinates[left]
                + weight * coordinates[right]
            )

        else:

            # Avoid interpolating toward
            # zero-filled missing coordinates
            output[index] = coordinates[nearest]

    return output, output_validity


# Normalize an individual sequence
def normalize_time(row):

    input_path = (
        PROJECT_ROOT / row["normalized_path"]
    )

    with np.load(
        input_path,
        allow_pickle=False
    ) as data:

        features = data["features"].copy()

        timestamps = data[
            "timestamps_ms"
        ].astype(np.float64)

        original_presence = data[
            "original_hand_presence"
        ].astype(bool)

        interpolation_mask = data[
            "interpolation_mask"
        ].astype(bool)

        effective_presence = data[
            "effective_hand_presence"
        ].astype(bool)

        pose_validity = data[
            "pose_validity"
        ].astype(bool)

        reference_validity = data[
            "reference_validity"
        ].astype(bool)

    # Validate the input
    if (
        features.ndim != 2
        or features.shape[1] != FEATURE_COUNT
        or len(features) < 2
    ):

        raise ValueError("Invalid sequence shape")

    if not np.isfinite(features).all():

        raise ValueError("Invalid feature values")

    if timestamps.shape != (len(features),):

        raise ValueError("Timestamp count mismatch")

    if not np.isfinite(timestamps).all():

        raise ValueError("Invalid timestamps")

    if np.any(np.diff(timestamps) <= 0):

        raise ValueError("Invalid timestamp order")

    original_frames = len(features)

    for mask in [
        original_presence,
        interpolation_mask,
        effective_presence
    ]:

        if mask.shape != (original_frames, 2):

            raise ValueError("Invalid hand mask shape")

    if pose_validity.shape != (
        original_frames, 6
    ):

        raise ValueError("Invalid pose mask shape")

    if reference_validity.shape != (
        original_frames,
    ):

        raise ValueError("Invalid reference mask shape")

    if not np.array_equal(
        effective_presence,
        original_presence | interpolation_mask
    ):

        raise ValueError("Inconsistent hand masks")

    if np.any(
        original_presence & interpolation_mask
    ):

        raise ValueError("Overlapping hand masks")

    # Create 32 equally spaced timestamps
    target_timestamps = np.linspace(
        timestamps[0],
        timestamps[-1],
        TARGET_FRAMES
    )

    (
        left_indices,
        right_indices,
        nearest_indices,
        alpha
    ) = get_resampling_indices(
        timestamps,
        target_timestamps
    )

    # Resample left-hand coordinates
    left_hand, left_validity = (
        resample_coordinates(
            features[:, 0:42],
            effective_presence[:, 0],
            left_indices,
            right_indices,
            nearest_indices,
            alpha
        )
    )

    # Resample right-hand coordinates
    right_hand, right_validity = (
        resample_coordinates(
            features[:, 42:84],
            effective_presence[:, 1],
            left_indices,
            right_indices,
            nearest_indices,
            alpha
        )
    )

    # Resample each upper-body landmark independently
    pose_coordinates = np.zeros(
        (TARGET_FRAMES, 12),
        dtype=np.float32
    )

    new_pose_validity = np.zeros(
        (TARGET_FRAMES, 6),
        dtype=bool
    )

    for point_index in range(6):

        start = 84 + point_index * 2

        end = start + 2

        point, validity = (
            resample_coordinates(
                features[:, start:end],
                pose_validity[:, point_index],
                left_indices,
                right_indices,
                nearest_indices,
                alpha
            )
        )

        pose_coordinates[
            :, point_index * 2:point_index * 2 + 2
        ] = point

        new_pose_validity[:, point_index] = (
            validity
        )

    # Preserve categorical masks using
    # nearest-neighbor resampling
    new_original_presence = (
        original_presence[nearest_indices].copy()
    )

    new_interpolation_mask = (
        interpolation_mask[nearest_indices].copy()
    )

    new_effective_presence = np.column_stack([
        left_validity,
        right_validity
    ])

    new_reference_validity = (
        reference_validity[nearest_indices].copy()
    )

    # Record coordinates affected by
    # temporal interpolation separately
    temporal_hand_interpolation = np.zeros(
        (TARGET_FRAMES, 2),
        dtype=bool
    )

    between_frames = (
        (left_indices != right_indices)
        & (alpha > 0)
        & (alpha < 1)
    )

    for hand_index in range(2):

        temporal_hand_interpolation[
            :, hand_index
        ] = (
            between_frames
            & effective_presence[
                left_indices, hand_index
            ]
            & effective_presence[
                right_indices, hand_index
            ]
        )

    # Combine the original 106-feature schema
    output_features = np.concatenate(
        [
            left_hand,
            right_hand,
            pose_coordinates,
            new_original_presence.astype(
                np.float32
            ),
            new_interpolation_mask.astype(
                np.float32
            ),
            new_pose_validity.astype(
                np.float32
            )
        ],
        axis=1
    ).astype(np.float32)

    # Validate the final output
    if output_features.shape != (
        TARGET_FRAMES,
        FEATURE_COUNT
    ):

        raise ValueError("Invalid output shape")

    if not np.isfinite(output_features).all():

        raise ValueError(
            "Non-finite output coordinates"
        )

    if not np.array_equal(
        new_effective_presence,
        new_original_presence
        | new_interpolation_mask
    ):

        raise ValueError(
            "Output hand masks are inconsistent"
        )

    # Confirm missing coordinates remain zero
    if np.any(
        left_hand[~left_validity] != 0
    ):

        raise ValueError(
            "Invalid missing left-hand coordinates"
        )

    if np.any(
        right_hand[~right_validity] != 0
    ):

        raise ValueError(
            "Invalid missing right-hand coordinates"
        )

    pose_points = pose_coordinates.reshape(
        TARGET_FRAMES, 6, 2
    )

    if np.any(
        pose_points[~new_pose_validity] != 0
    ):

        raise ValueError(
            "Invalid missing pose coordinates"
        )

    # Calculate quality statistics
    hand_coverage_before = float(
        effective_presence.any(axis=1).mean()
    )

    hand_coverage_after = float(
        new_effective_presence.any(axis=1).mean()
    )

    shoulder_coverage = float(
        (
            new_pose_validity[:, 0]
            & new_pose_validity[:, 1]
        ).mean()
    )

    duration_seconds = float(
        (timestamps[-1] - timestamps[0]) / 1000
    )

    if original_frames < TARGET_FRAMES:

        resampling_type = "upsampled"

    elif original_frames > TARGET_FRAMES:

        resampling_type = "downsampled"

    else:

        resampling_type = "same_length"

    warnings = []

    if row["status"] == "review_required":

        warnings.append(
            "Source sequence requires review"
        )

    if hand_coverage_after < MIN_HAND_COVERAGE:

        warnings.append(
            "Low hand coverage after resampling"
        )

    if shoulder_coverage < MIN_SHOULDER_COVERAGE:

        warnings.append(
            "Low shoulder coverage after resampling"
        )

    if (
        hand_coverage_before
        - hand_coverage_after
    ) > 0.10:

        warnings.append(
            "Hand coverage decreased by over 10 percentage points"
        )

    status = (
        "review_required"
        if warnings
        else "normalized"
    )

    # Create output folder
    sign_folder = (
        TEMPORAL_DIR
        / row["gloss"].replace(" ", "_")
    )

    sign_folder.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        sign_folder / f"{row['video_id']}.npz"
    )

    # Save fixed-length sequence
    np.savez_compressed(
        output_path,

        features=output_features,

        timestamps_ms=(
            target_timestamps
            - target_timestamps[0]
        ),

        normalized_time=np.linspace(
            0, 1, TARGET_FRAMES,
            dtype=np.float32
        ),

        gloss=str(row["gloss"]),

        video_id=str(row["video_id"]),

        signer_id=str(row["signer_id"]),

        original_split=str(
            row["original_split"]
        ),

        original_hand_presence=(
            new_original_presence.astype(np.uint8)
        ),

        interpolation_mask=(
            new_interpolation_mask.astype(np.uint8)
        ),

        effective_hand_presence=(
            new_effective_presence.astype(np.uint8)
        ),

        temporal_hand_interpolation=(
            temporal_hand_interpolation.astype(np.uint8)
        ),

        pose_validity=(
            new_pose_validity.astype(np.uint8)
        ),

        reference_validity=(
            new_reference_validity.astype(np.uint8)
        ),

        source_left_indices=left_indices,

        source_right_indices=right_indices,

        source_nearest_indices=nearest_indices,

        source_interpolation_weights=alpha,

        original_frame_count=np.int32(
            original_frames
        ),

        original_duration_seconds=np.float32(
            duration_seconds
        ),

        temporal_normalization_version="1.0"
    )

    return {
        "gloss": row["gloss"],

        "video_id": row["video_id"],

        "signer_id": row["signer_id"],

        "original_split": row["original_split"],

        "original_frames": original_frames,

        "output_frames": TARGET_FRAMES,

        "features_per_frame": FEATURE_COUNT,

        "resampling_type": resampling_type,

        "original_duration_seconds": round(
            duration_seconds, 3
        ),

        "hand_coverage_before_percent": round(
            hand_coverage_before * 100, 2
        ),

        "hand_coverage_after_percent": round(
            hand_coverage_after * 100, 2
        ),

        "shoulder_coverage_percent": round(
            shoulder_coverage * 100, 2
        ),

        "temporal_interpolated_hand_observations": int(
            temporal_hand_interpolation.sum()
        ),

        "maximum_absolute_coordinate": round(
            float(
                np.abs(
                    output_features[:, :96]
                ).max()
            ),
            6
        ),

        "status": status,

        "warning": "; ".join(warnings),

        "temporal_path": str(
            output_path.relative_to(PROJECT_ROOT)
        )
    }


print("=" * 65)
print("CUEIN - TEMPORAL NORMALIZATION")
print("=" * 65)

print(f"\nAvailable sequences: {len(videos)}")

print(f"Target frames: {TARGET_FRAMES}")

print(f"Features per frame: {FEATURE_COUNT}")

results = []


# Process all spatially normalized sequences
for index, row in videos.iterrows():

    print(
        f"\n[{index + 1}/{len(videos)}] "
        f"{row['gloss'].upper()} | "
        f"Video {row['video_id']}"
    )

    try:

        result = normalize_time(row)

        print(
            f"Original frames: "
            f"{result['original_frames']}"
        )

        print(
            f"Output frames: "
            f"{result['output_frames']}"
        )

        print(
            f"Output shape: "
            f"({TARGET_FRAMES}, {FEATURE_COUNT})"
        )

        print(
            f"Resampling: "
            f"{result['resampling_type']}"
        )

        print(
            f"Hand coverage before: "
            f"{result['hand_coverage_before_percent']}%"
        )

        print(
            f"Hand coverage after: "
            f"{result['hand_coverage_after_percent']}%"
        )

        print(
            f"Shoulder coverage: "
            f"{result['shoulder_coverage_percent']}%"
        )

        print(f"Status: {result['status']}")

        if result["warning"]:

            print(f"Warning: {result['warning']}")

    except Exception as error:

        result = {
            "gloss": row["gloss"],
            "video_id": row["video_id"],
            "signer_id": row["signer_id"],
            "status": "failed",
            "warning": str(error)
        }

        print(f"Normalization failed: {error}")

    results.append(result)


# Save report
summary = pd.DataFrame(results)

report_path = (
    PROCESSED_DIR
    / "temporal_normalization_report.csv"
)

summary.to_csv(
    report_path,
    index=False
)


# Save preprocessing configuration
configuration = {
    "version": "1.0",

    "target_frames": TARGET_FRAMES,

    "features_per_frame": FEATURE_COUNT,

    "output_shape": [
        TARGET_FRAMES,
        FEATURE_COUNT
    ],

    "method": "Uniform timestamp-based resampling",

    "coordinate_interpolation": (
        "Linear interpolation between valid observations"
    ),

    "missing_coordinate_method": (
        "Nearest valid observation when the nearest "
        "source frame is valid; otherwise zero"
    ),

    "mask_resampling": "Nearest neighbor",

    "original_detection_masks_preserved_by_resampling": True,

    "temporal_interpolation_mask_saved_separately": True,

    "source_frame_indices_saved": True,

    "original_duration_preserved_as_metadata": True,

    "minimum_hand_coverage": MIN_HAND_COVERAGE,

    "minimum_shoulder_coverage":
        MIN_SHOULDER_COVERAGE,

    "original_sequences_preserved": True
}

with open(
    TEMPORAL_DIR
    / "temporal_normalization_config.json",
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
print("TEMPORAL NORMALIZATION SUMMARY")
print("=" * 65)

print(f"\nTotal sequences processed: {len(summary)}")

print("\nNORMALIZATION STATUS")

print(
    summary["status"]
    .value_counts()
    .to_string()
)

successful = summary[
    summary["status"].isin(
        ["normalized", "review_required"]
    )
]

if not successful.empty:

    print(f"\nSaved sequences: {len(successful)}")

    print(
        f"Individual sequence shape: "
        f"({TARGET_FRAMES}, {FEATURE_COUNT})"
    )

    print(
        f"Combined dataset shape: "
        f"({len(successful)}, "
        f"{TARGET_FRAMES}, "
        f"{FEATURE_COUNT})"
    )

    print(
        f"Total output frames: "
        f"{int(successful['output_frames'].sum())}"
    )

    print("\nRESAMPLING DISTRIBUTION")

    print(
        successful["resampling_type"]
        .value_counts()
        .to_string()
    )

    print("\nSEQUENCES PER SIGN")

    print(
        successful["gloss"]
        .value_counts()
        .to_string()
    )

    print("\nHAND COVERAGE COMPARISON")

    print(
        f"Before temporal normalization: "
        f"{successful['hand_coverage_before_percent'].mean():.2f}%"
    )

    print(
        f"After temporal normalization: "
        f"{successful['hand_coverage_after_percent'].mean():.2f}%"
    )

    print(
        f"Average shoulder coverage: "
        f"{successful['shoulder_coverage_percent'].mean():.2f}%"
    )

    print("\nCOVERAGE PER SIGN")

    print(
        successful.groupby("gloss")[
            [
                "hand_coverage_before_percent",
                "hand_coverage_after_percent",
                "shoulder_coverage_percent"
            ]
        ].mean().round(2).to_string()
    )

    print("\nOUTPUT SHAPE DISTRIBUTION")

    print(
        successful.groupby(
            [
                "output_frames",
                "features_per_frame"
            ]
        ).size().to_string()
    )


attention = summary[
    summary["status"] != "normalized"
]

if not attention.empty:

    print("\nSEQUENCES REQUIRING ATTENTION")

    print(
        attention[
            [
                "gloss",
                "video_id",
                "status",
                "warning"
            ]
        ].to_string(index=False)
    )

print(f"\nNormalization report: {report_path}")

print(f"Temporal dataset: {TEMPORAL_DIR}")

print("\nTEMPORAL NORMALIZATION COMPLETED")
