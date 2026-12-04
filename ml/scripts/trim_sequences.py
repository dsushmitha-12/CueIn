
import json
from pathlib import Path

import numpy as np
import pandas as pd


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

LANDMARK_DIR = PROJECT_ROOT / "data" / "landmarks"

TRIMMED_DIR = PROJECT_ROOT / "data" / "trimmed"

TRIMMED_DIR.mkdir(parents=True, exist_ok=True)


# Preprocessing configuration
FEATURE_COUNT = 158

BUFFER_MS = 100

MIN_SEQUENCE_FRAMES = 5

MIN_HAND_COVERAGE = 0.70


# Load extraction report
report = pd.read_csv(
    PROCESSED_DIR / "landmark_extraction_report.csv",
    dtype={"video_id": str}
)

videos = report[
    report["status"].isin(
        ["extracted", "review_required"]
    )
].reset_index(drop=True)


# Calculate the longest consecutive missing-hand gap
def longest_missing_gap(hand_detected):

    longest = 0
    current = 0

    for detected in hand_detected:

        if detected:

            current = 0

        else:

            current += 1

            longest = max(longest, current)

    return longest


# Trim an individual landmark sequence
def trim_sequence(row):

    input_path = (
        PROJECT_ROOT / row["landmark_path"]
    )

    # Load original numerical data
    with np.load(
        input_path,
        allow_pickle=False
    ) as data:

        features = data["features"]

        timestamps = data["timestamps_ms"]

        fps = float(data["fps"])

        metadata = {
            key: data[key].copy()
            for key in data.files
            if key not in [
                "features",
                "timestamps_ms"
            ]
        }

    # Validate the original sequence
    if (
        features.ndim != 2
        or features.shape[1] != FEATURE_COUNT
        or len(features) == 0
    ):

        raise ValueError("Invalid sequence shape")

    if not np.isfinite(features).all():

        raise ValueError("Invalid numerical values")

    if len(timestamps) != len(features):

        raise ValueError("Timestamp count mismatch")

    if np.any(np.diff(timestamps) <= 0):

        raise ValueError("Invalid timestamp ordering")

    if not np.isfinite(fps) or fps <= 0:

        raise ValueError("Invalid frame rate")

    original_frames = len(features)

    # Identify frames containing at least one hand
    hand_detected = (
        features[:, 150:152].sum(axis=1) > 0
    )

    detected_indices = np.flatnonzero(
        hand_detected
    )

    if len(detected_indices) == 0:

        raise ValueError(
            "No hands detected in entire sequence"
        )

    # Identify first and last detected hand frames
    first_detected = int(detected_indices[0])

    last_detected = int(detected_indices[-1])

    # Add a small time buffer around the detected interval
    start_time = (
        timestamps[first_detected] - BUFFER_MS
    )

    end_time = (
        timestamps[last_detected] + BUFFER_MS
    )

    start_frame = int(
        np.searchsorted(
            timestamps,
            start_time,
            side="left"
        )
    )

    end_frame = int(
        np.searchsorted(
            timestamps,
            end_time,
            side="right"
        )
    )

    # Preserve the entire interval, including internal gaps
    trimmed_features = features[
        start_frame:end_frame
    ].copy()

    trimmed_timestamps = timestamps[
        start_frame:end_frame
    ].copy()

    # Reset the starting timestamp to zero
    trimmed_timestamps -= trimmed_timestamps[0]

    trimmed_frames = len(trimmed_features)

    removed_frames = (
        original_frames - trimmed_frames
    )

    # Calculate detection coverage
    trimmed_hand_detected = (
        trimmed_features[:, 150:152].sum(axis=1) > 0
    )

    original_coverage = float(
        hand_detected.mean()
    )

    trimmed_coverage = float(
        trimmed_hand_detected.mean()
    )

    # Check missing frames inside the detected interval
    active_hand_detected = hand_detected[
        first_detected:last_detected + 1
    ]

    active_coverage = float(
        active_hand_detected.mean()
    )

    internal_missing_frames = int(
        (~active_hand_detected).sum()
    )

    longest_gap = longest_missing_gap(
        active_hand_detected
    )

    # Calculate shoulder coverage
    shoulder_detected = (
        (trimmed_features[:, 152] == 1)
        & (trimmed_features[:, 153] == 1)
    )

    shoulder_coverage = float(
        shoulder_detected.mean()
    )

    warnings = []

    if trimmed_frames < MIN_SEQUENCE_FRAMES:

        warnings.append("Sequence too short")

    if trimmed_coverage < MIN_HAND_COVERAGE:

        warnings.append(
            "Low hand coverage after trimming"
        )

    if internal_missing_frames > 0:

        warnings.append(
            "Missing hand frames inside detected interval"
        )

    if shoulder_coverage < 0.70:

        warnings.append("Low shoulder coverage")

    status = (
        "review_required"
        if warnings
        else "trimmed"
    )

    # Create output folder
    sign_folder = (
        TRIMMED_DIR
        / row["gloss"].replace(" ", "_")
    )

    sign_folder.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        sign_folder / f"{row['video_id']}.npz"
    )

    # Preserve original metadata
    metadata["preprocessing_version"] = "1.0"

    metadata["trim_start_frame"] = np.int32(
        start_frame
    )

    metadata["trim_end_exclusive"] = np.int32(
        end_frame
    )

    metadata["original_frame_count"] = np.int32(
        original_frames
    )

    metadata["buffer_ms"] = np.int32(
        BUFFER_MS
    )

    # Save trimmed sequence
    np.savez_compressed(
        output_path,
        features=trimmed_features,
        timestamps_ms=trimmed_timestamps,
        **metadata
    )

    return {
        "gloss": row["gloss"],
        "video_id": row["video_id"],
        "signer_id": row["signer_id"],
        "original_split": row["original_split"],
        "original_frames": original_frames,
        "trimmed_frames": trimmed_frames,
        "removed_frames": removed_frames,
        "removed_percent": round(
            removed_frames / original_frames * 100,
            2
        ),
        "trim_start_frame": start_frame,
        "trim_end_exclusive": end_frame,
        "original_hand_coverage_percent": round(
            original_coverage * 100,
            2
        ),
        "trimmed_hand_coverage_percent": round(
            trimmed_coverage * 100,
            2
        ),
        "active_hand_coverage_percent": round(
            active_coverage * 100,
            2
        ),
        "internal_missing_frames":
            internal_missing_frames,
        "longest_internal_gap_frames":
            longest_gap,
        "shoulder_coverage_percent": round(
            shoulder_coverage * 100,
            2
        ),
        "trimmed_duration_seconds": round(
            trimmed_frames / fps,
            3
        ),
        "status": status,
        "warning": "; ".join(warnings),
        "trimmed_path": str(
            output_path.relative_to(PROJECT_ROOT)
        )
    }


print("=" * 65)
print("CUEIN - SIGNING SEQUENCE TRIMMING")
print("=" * 65)

print(f"\nAvailable sequences: {len(videos)}")

print(f"Boundary buffer: {BUFFER_MS} ms")

results = []


# Process all extracted sequences
for index, row in videos.iterrows():

    print(
        f"\n[{index + 1}/{len(videos)}] "
        f"{row['gloss'].upper()} | "
        f"Video {row['video_id']}"
    )

    try:

        result = trim_sequence(row)

        print(
            f"Original frames: "
            f"{result['original_frames']}"
        )

        print(
            f"Trimmed frames: "
            f"{result['trimmed_frames']}"
        )

        print(
            f"Removed frames: "
            f"{result['removed_frames']}"
        )

        print(
            f"Original hand coverage: "
            f"{result['original_hand_coverage_percent']}%"
        )

        print(
            f"Trimmed hand coverage: "
            f"{result['trimmed_hand_coverage_percent']}%"
        )

        print(
            f"Active hand coverage: "
            f"{result['active_hand_coverage_percent']}%"
        )

        print(
            f"Internal missing frames: "
            f"{result['internal_missing_frames']}"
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

        print(f"Trimming failed: {error}")

    results.append(result)


# Save preprocessing report
summary = pd.DataFrame(results)

report_path = (
    PROCESSED_DIR / "sequence_trimming_report.csv"
)

summary.to_csv(
    report_path,
    index=False
)


# Save preprocessing configuration
configuration = {
    "version": "1.0",
    "source_schema_version": "1.0",
    "features_per_frame": FEATURE_COUNT,
    "boundary_buffer_ms": BUFFER_MS,
    "minimum_sequence_frames": MIN_SEQUENCE_FRAMES,
    "minimum_hand_coverage": MIN_HAND_COVERAGE,
    "trimming_method": (
        "First and last detected hand "
        "with temporal boundary buffer"
    ),
    "internal_missing_frames_preserved": True,
    "original_sequences_preserved": True
}

with open(
    TRIMMED_DIR / "preprocessing_config.json",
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
print("SEQUENCE TRIMMING SUMMARY")
print("=" * 65)

print(f"\nTotal sequences processed: {len(summary)}")

print("\nTRIMMING STATUS")

print(
    summary["status"]
    .value_counts()
    .to_string()
)

successful = summary[
    summary["status"].isin(
        ["trimmed", "review_required"]
    )
]

if not successful.empty:

    original_total = int(
        successful["original_frames"].sum()
    )

    trimmed_total = int(
        successful["trimmed_frames"].sum()
    )

    removed_total = (
        original_total - trimmed_total
    )

    print(f"\nSaved sequences: {len(successful)}")

    print(f"Original total frames: {original_total}")

    print(f"Trimmed total frames: {trimmed_total}")

    print(f"Total removed frames: {removed_total}")

    print(
        f"Dataset frame reduction: "
        f"{removed_total / original_total * 100:.2f}%"
    )

    print("\nAVERAGE HAND COVERAGE")

    print(
        f"Before trimming: "
        f"{successful['original_hand_coverage_percent'].mean():.2f}%"
    )

    print(
        f"After trimming: "
        f"{successful['trimmed_hand_coverage_percent'].mean():.2f}%"
    )

    print(
        f"Inside detected interval: "
        f"{successful['active_hand_coverage_percent'].mean():.2f}%"
    )

    print("\nCOVERAGE COMPARISON PER SIGN")

    print(
        successful.groupby("gloss")[
            [
                "original_hand_coverage_percent",
                "trimmed_hand_coverage_percent",
                "active_hand_coverage_percent"
            ]
        ].mean().round(2).to_string()
    )

    print("\nINTERNAL MISSING FRAME ANALYSIS")

    print(
        f"Sequences with no internal missing frames: "
        f"{(successful['internal_missing_frames'] == 0).sum()}"
    )

    print(
        f"Sequences with internal missing frames: "
        f"{(successful['internal_missing_frames'] > 0).sum()}"
    )

    print(
        f"Longest internal missing gap: "
        f"{int(successful['longest_internal_gap_frames'].max())} frames"
    )


attention = summary[
    summary["status"] != "trimmed"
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

print(f"\nTrimming report: {report_path}")

print(f"Trimmed dataset: {TRIMMED_DIR}")

print("\nSEQUENCE TRIMMING COMPLETED")
