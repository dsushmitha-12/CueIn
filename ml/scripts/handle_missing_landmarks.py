
import json
from pathlib import Path

import numpy as np
import pandas as pd


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

CLEANED_DIR = PROJECT_ROOT / "data" / "cleaned"

CLEANED_DIR.mkdir(parents=True, exist_ok=True)


# Configuration
FEATURE_COUNT = 158

MAX_GAP_FRAMES = 3

MAX_BRIDGE_MS = 180


# Load trimming report
report = pd.read_csv(
    PROCESSED_DIR / "sequence_trimming_report.csv",
    dtype={"video_id": str}
)

videos = report[
    report["status"].isin(
        ["trimmed", "review_required"]
    )
].reset_index(drop=True)


# Find missing intervals
def find_missing_intervals(presence):

    intervals = []

    index = 0

    while index < len(presence):

        if presence[index]:

            index += 1
            continue

        start = index

        while (
            index < len(presence)
            and not presence[index]
        ):

            index += 1

        end = index

        intervals.append((start, end))

    return intervals


# Interpolate short gaps for one hand
def interpolate_hand(
    features,
    timestamps,
    coordinate_start,
    coordinate_end,
    presence_index
):

    presence = (
        features[:, presence_index] == 1
    )

    interpolated = np.zeros(
        len(features),
        dtype=bool
    )

    intervals = find_missing_intervals(
        presence
    )

    filled_gaps = 0

    for start, end in intervals:

        gap_length = end - start

        # Do not fill leading or trailing gaps
        if start == 0 or end == len(features):

            continue

        # Do not fill long gaps
        if gap_length > MAX_GAP_FRAMES:

            continue

        previous_index = start - 1

        next_index = end

        if not (
            presence[previous_index]
            and presence[next_index]
        ):

            continue

        previous_time = timestamps[
            previous_index
        ]

        next_time = timestamps[
            next_index
        ]

        time_difference = (
            next_time - previous_time
        )

        if (
            time_difference <= 0
            or time_difference > MAX_BRIDGE_MS
        ):

            continue

        previous_coordinates = features[
            previous_index,
            coordinate_start:coordinate_end
        ].copy()

        next_coordinates = features[
            next_index,
            coordinate_start:coordinate_end
        ].copy()

        # Estimate missing coordinates
        # using actual frame timestamps
        for frame_index in range(start, end):

            alpha = (
                timestamps[frame_index]
                - previous_time
            ) / time_difference

            estimated_coordinates = (
                (1 - alpha) * previous_coordinates
                + alpha * next_coordinates
            )

            features[
                frame_index,
                coordinate_start:coordinate_end
            ] = estimated_coordinates

            interpolated[frame_index] = True

        filled_gaps += 1

    return interpolated, filled_gaps


# Count missing frames between first
# and last available hand observations
def count_internal_missing(presence):

    detected = np.flatnonzero(presence)

    if len(detected) == 0:

        return 0

    active = presence[
        detected[0]:detected[-1] + 1
    ]

    return int((~active).sum())


# Clean an individual sequence
def clean_sequence(row):

    input_path = (
        PROJECT_ROOT / row["trimmed_path"]
    )

    with np.load(
        input_path,
        allow_pickle=False
    ) as data:

        features = data["features"].copy()

        timestamps = data[
            "timestamps_ms"
        ].copy()

        metadata = {
            key: data[key].copy()
            for key in data.files
            if key not in [
                "features",
                "timestamps_ms"
            ]
        }

    # Validate sequence
    if (
        features.ndim != 2
        or features.shape[1] != FEATURE_COUNT
        or len(features) == 0
    ):

        raise ValueError("Invalid sequence shape")

    if not np.isfinite(features).all():

        raise ValueError("Invalid feature values")

    if len(timestamps) != len(features):

        raise ValueError("Timestamp count mismatch")

    if np.any(np.diff(timestamps) <= 0):

        raise ValueError("Invalid timestamp order")

    # Preserve original hand detection indicators
    original_presence = (
        features[:, 150:152] == 1
    ).copy()

    original_any_hand = (
        original_presence.any(axis=1)
    )

    original_internal_missing = (
        count_internal_missing(
            original_any_hand
        )
    )

    # Interpolate left-hand coordinates
    left_interpolated, left_gaps = (
        interpolate_hand(
            features,
            timestamps,
            coordinate_start=0,
            coordinate_end=63,
            presence_index=150
        )
    )

    # Interpolate right-hand coordinates
    right_interpolated, right_gaps = (
        interpolate_hand(
            features,
            timestamps,
            coordinate_start=63,
            coordinate_end=126,
            presence_index=151
        )
    )

    # Record which coordinates were estimated
    interpolation_mask = np.column_stack([
        left_interpolated,
        right_interpolated
    ])

    # Effective availability includes detected
    # and interpolated hand coordinates
    effective_presence = (
        original_presence
        | interpolation_mask
    )

    effective_any_hand = (
        effective_presence.any(axis=1)
    )

    remaining_internal_missing = (
        count_internal_missing(
            effective_any_hand
        )
    )

    left_remaining = count_internal_missing(
        effective_presence[:, 0]
    )

    right_remaining = count_internal_missing(
        effective_presence[:, 1]
    )

    # Calculate active interval coverage
    active_indices = np.flatnonzero(
        effective_any_hand
    )

    if len(active_indices) == 0:

        raise ValueError(
            "No available hand coordinates"
        )

    active_coverage = float(
        effective_any_hand[
            active_indices[0]:
            active_indices[-1] + 1
        ].mean()
    )

    warnings = []

    if remaining_internal_missing > 0:

        warnings.append(
            "Remaining internal missing hand frames"
        )

    if left_remaining > 0 or right_remaining > 0:

        warnings.append(
            "Remaining per-hand internal gaps"
        )

    if row["status"] == "review_required":

        warnings.append(
            "Source sequence requires review"
        )

    if not np.isfinite(features).all():

        raise ValueError(
            "Non-finite values after interpolation"
        )

    # Original detection indicators must not change
    if not np.array_equal(
        features[:, 150:152] == 1,
        original_presence
    ):

        raise ValueError(
            "Original detection indicators changed"
        )

    status = (
        "review_required"
        if warnings
        else "cleaned"
    )

    # Save cleaned sequence
    sign_folder = (
        CLEANED_DIR
        / row["gloss"].replace(" ", "_")
    )

    sign_folder.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        sign_folder / f"{row['video_id']}.npz"
    )

    metadata["cleaning_version"] = "1.0"

    np.savez_compressed(
        output_path,
        features=features,
        timestamps_ms=timestamps,
        original_hand_presence=(
            original_presence.astype(np.uint8)
        ),
        interpolation_mask=(
            interpolation_mask.astype(np.uint8)
        ),
        effective_hand_presence=(
            effective_presence.astype(np.uint8)
        ),
        **metadata
    )

    return {
        "gloss": row["gloss"],
        "video_id": row["video_id"],
        "signer_id": row["signer_id"],
        "original_split": row["original_split"],
        "total_frames": len(features),
        "features_per_frame": FEATURE_COUNT,
        "left_interpolated_frames": int(
            left_interpolated.sum()
        ),
        "right_interpolated_frames": int(
            right_interpolated.sum()
        ),
        "total_interpolated_hand_observations": int(
            interpolation_mask.sum()
        ),
        "interpolated_unique_frames": int(
            interpolation_mask.any(axis=1).sum()
        ),
        "filled_gaps": left_gaps + right_gaps,
        "original_internal_missing_frames":
            original_internal_missing,
        "remaining_internal_missing_frames":
            remaining_internal_missing,
        "left_remaining_internal_missing":
            left_remaining,
        "right_remaining_internal_missing":
            right_remaining,
        "original_hand_coverage_percent": round(
            original_any_hand.mean() * 100,
            2
        ),
        "effective_hand_coverage_percent": round(
            effective_any_hand.mean() * 100,
            2
        ),
        "effective_active_coverage_percent": round(
            active_coverage * 100,
            2
        ),
        "status": status,
        "warning": "; ".join(warnings),
        "cleaned_path": str(
            output_path.relative_to(PROJECT_ROOT)
        )
    }


print("=" * 65)
print("CUEIN - MISSING LANDMARK HANDLING")
print("=" * 65)

print(f"\nAvailable sequences: {len(videos)}")

print(f"Maximum gap: {MAX_GAP_FRAMES} frames")

results = []


# Process all trimmed sequences
for index, row in videos.iterrows():

    print(
        f"\n[{index + 1}/{len(videos)}] "
        f"{row['gloss'].upper()} | "
        f"Video {row['video_id']}"
    )

    try:

        result = clean_sequence(row)

        print(
            f"Left-hand interpolated frames: "
            f"{result['left_interpolated_frames']}"
        )

        print(
            f"Right-hand interpolated frames: "
            f"{result['right_interpolated_frames']}"
        )

        print(
            f"Internal missing frames before: "
            f"{result['original_internal_missing_frames']}"
        )

        print(
            f"Internal missing frames after: "
            f"{result['remaining_internal_missing_frames']}"
        )

        print(
            f"Effective active coverage: "
            f"{result['effective_active_coverage_percent']}%"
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

        print(f"Cleaning failed: {error}")

    results.append(result)


# Save cleaning report
summary = pd.DataFrame(results)

report_path = (
    PROCESSED_DIR / "landmark_cleaning_report.csv"
)

summary.to_csv(
    report_path,
    index=False
)


# Save cleaning configuration
configuration = {
    "version": "1.0",
    "features_per_frame": FEATURE_COUNT,
    "method": "Timestamp-based linear interpolation",
    "maximum_gap_frames": MAX_GAP_FRAMES,
    "maximum_bridge_ms": MAX_BRIDGE_MS,
    "hand_order": ["Left", "Right"],
    "leading_gaps_filled": False,
    "trailing_gaps_filled": False,
    "original_detection_indicators_preserved": True,
    "interpolation_mask_saved": True,
    "effective_hand_presence_saved": True,
    "pose_coordinates_modified": False
}

with open(
    CLEANED_DIR / "cleaning_config.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        configuration,
        file,
        indent=4
    )


# Display final summary
print("\n" + "=" * 65)
print("LANDMARK CLEANING SUMMARY")
print("=" * 65)

print(f"\nTotal sequences processed: {len(summary)}")

print("\nCLEANING STATUS")

print(
    summary["status"]
    .value_counts()
    .to_string()
)

successful = summary[
    summary["status"].isin(
        ["cleaned", "review_required"]
    )
]

if not successful.empty:

    print(f"\nSaved sequences: {len(successful)}")

    print(
        f"Total frames preserved: "
        f"{int(successful['total_frames'].sum())}"
    )

    print(
        f"Total filled gaps: "
        f"{int(successful['filled_gaps'].sum())}"
    )

    print(
        f"Interpolated hand observations: "
        f"{int(successful['total_interpolated_hand_observations'].sum())}"
    )

    print(
        f"Unique frames containing interpolation: "
        f"{int(successful['interpolated_unique_frames'].sum())}"
    )

    print("\nINTERNAL MISSING FRAME COMPARISON")

    print(
        f"Before cleaning: "
        f"{int(successful['original_internal_missing_frames'].sum())}"
    )

    print(
        f"After cleaning: "
        f"{int(successful['remaining_internal_missing_frames'].sum())}"
    )

    print(
        f"Sequences with no remaining "
        f"any-hand internal gaps: "
        f"{(successful['remaining_internal_missing_frames'] == 0).sum()}"
    )

    print("\nAVERAGE HAND COVERAGE")

    print(
        f"Original detection coverage: "
        f"{successful['original_hand_coverage_percent'].mean():.2f}%"
    )

    print(
        f"Effective coverage after interpolation: "
        f"{successful['effective_hand_coverage_percent'].mean():.2f}%"
    )

    print(
        f"Effective active interval coverage: "
        f"{successful['effective_active_coverage_percent'].mean():.2f}%"
    )

    print("\nCOVERAGE COMPARISON PER SIGN")

    print(
        successful.groupby("gloss")[
            [
                "original_hand_coverage_percent",
                "effective_hand_coverage_percent",
                "effective_active_coverage_percent"
            ]
        ].mean().round(2).to_string()
    )


attention = summary[
    summary["status"] != "cleaned"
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

print(f"\nCleaning report: {report_path}")

print(f"Cleaned dataset: {CLEANED_DIR}")

print("\nLANDMARK CLEANING COMPLETED")
