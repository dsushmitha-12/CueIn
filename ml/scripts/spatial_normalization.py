
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

RAW_VIDEO_DIR = PROJECT_ROOT / "data" / "raw" / "videos"

NORMALIZED_DIR = PROJECT_ROOT / "data" / "normalized"

NORMALIZED_DIR.mkdir(parents=True, exist_ok=True)


# Configuration
INPUT_FEATURE_COUNT = 158

OUTPUT_FEATURE_COUNT = 106

MIN_SHOULDER_WIDTH = 0.01

MIN_SHOULDER_COVERAGE = 0.70


# Load cleaning report
report = pd.read_csv(
    PROCESSED_DIR / "landmark_cleaning_report.csv",
    dtype={"video_id": str}
)

videos = report[
    report["status"].isin(
        ["cleaned", "review_required"]
    )
].reset_index(drop=True)


# Obtain original video dimensions
def get_video_dimensions(gloss, video_id):

    video_path = (
        RAW_VIDEO_DIR
        / gloss.replace(" ", "_")
        / f"{video_id}.mp4"
    )

    capture = cv2.VideoCapture(str(video_path))

    try:

        if not capture.isOpened():

            raise ValueError(
                f"Cannot open video: {video_path}"
            )

        width = int(
            capture.get(cv2.CAP_PROP_FRAME_WIDTH)
        )

        height = int(
            capture.get(cv2.CAP_PROP_FRAME_HEIGHT)
        )

        if width <= 0 or height <= 0:

            raise ValueError(
                "Invalid video dimensions"
            )

        return width, height

    finally:

        capture.release()


# Normalize an individual sequence
def normalize_sequence(row):

    input_path = (
        PROJECT_ROOT / row["cleaned_path"]
    )

    with np.load(
        input_path,
        allow_pickle=False
    ) as data:

        features = data["features"].copy()

        timestamps = data[
            "timestamps_ms"
        ].copy()

        original_presence = data[
            "original_hand_presence"
        ].astype(bool)

        interpolation_mask = data[
            "interpolation_mask"
        ].astype(bool)

        effective_presence = data[
            "effective_hand_presence"
        ].astype(bool)

    # Validate original sequence
    if (
        features.ndim != 2
        or features.shape[1] != INPUT_FEATURE_COUNT
        or len(features) == 0
    ):

        raise ValueError("Invalid feature shape")

    if not np.isfinite(features).all():

        raise ValueError("Invalid numerical values")

    frame_count = len(features)

    if len(timestamps) != frame_count:

        raise ValueError("Timestamp count mismatch")

    if not np.isfinite(timestamps).all():

        raise ValueError("Invalid timestamps")

    if np.any(np.diff(timestamps) <= 0):

        raise ValueError("Invalid timestamp order")

    for mask in [
        original_presence,
        interpolation_mask,
        effective_presence
    ]:

        if mask.shape != (frame_count, 2):

            raise ValueError("Invalid hand mask shape")

    if not np.array_equal(
        effective_presence,
        original_presence | interpolation_mask
    ):

        raise ValueError("Inconsistent hand masks")

    if np.any(
        original_presence & interpolation_mask
    ):

        raise ValueError(
            "Detected and interpolated masks overlap"
        )

    # Obtain original video aspect ratio
    width, height = get_video_dimensions(
        row["gloss"],
        row["video_id"]
    )

    aspect_ratio = width / height

    # Extract left-hand landmarks
    left_hand = features[
        :, 0:63
    ].reshape(frame_count, 21, 3).copy()

    # Extract right-hand landmarks
    right_hand = features[
        :, 63:126
    ].reshape(frame_count, 21, 3).copy()

    # Extract upper-body landmarks
    pose = features[
        :, 126:144
    ].reshape(frame_count, 6, 3).copy()

    # Extract pose validity indicators
    pose_validity = (
        features[:, 152:158] == 1
    )

    # Use only x and y coordinates
    left_xy = left_hand[:, :, :2].copy()

    right_xy = right_hand[:, :, :2].copy()

    pose_xy = pose[:, :, :2].copy()

    # Correct x coordinates for video aspect ratio
    left_xy[:, :, 0] *= aspect_ratio

    right_xy[:, :, 0] *= aspect_ratio

    pose_xy[:, :, 0] *= aspect_ratio

    # Identify frames with both shoulders available
    shoulder_validity = (
        pose_validity[:, 0]
        & pose_validity[:, 1]
    )

    # Calculate shoulder distances
    shoulder_widths = np.linalg.norm(
        pose_xy[:, 0] - pose_xy[:, 1],
        axis=1
    )

    # Reject invalid or nearly zero shoulder widths
    valid_reference = (
        shoulder_validity
        & np.isfinite(shoulder_widths)
        & (shoulder_widths > MIN_SHOULDER_WIDTH)
    )

    valid_indices = np.flatnonzero(
        valid_reference
    )

    if len(valid_indices) == 0:

        raise ValueError(
            "No valid shoulder reference frames"
        )

    # Use median shoulder width as a stable
    # reference scale for the entire sequence
    reference_scale = float(
        np.median(
            shoulder_widths[valid_reference]
        )
    )

    # Calculate shoulder midpoint per frame
    shoulder_centers = (
        pose_xy[:, 0]
        + pose_xy[:, 1]
    ) / 2

    # Fill missing reference positions using
    # neighboring valid shoulder observations
    reference_centers = np.zeros(
        (frame_count, 2),
        dtype=np.float32
    )

    for coordinate in range(2):

        reference_centers[:, coordinate] = (
            np.interp(
                timestamps,
                timestamps[valid_indices],
                shoulder_centers[
                    valid_indices,
                    coordinate
                ]
            )
        )

    # Normalize coordinates relative to shoulders
    normalized_left = (
        left_xy
        - reference_centers[:, None, :]
    ) / reference_scale

    normalized_right = (
        right_xy
        - reference_centers[:, None, :]
    ) / reference_scale

    normalized_pose = (
        pose_xy
        - reference_centers[:, None, :]
    ) / reference_scale

    # Keep missing landmarks at zero
    # rather than treating them as real coordinates
    normalized_left[
        ~effective_presence[:, 0]
    ] = 0

    normalized_right[
        ~effective_presence[:, 1]
    ] = 0

    normalized_pose[
        ~pose_validity
    ] = 0

    # Flatten coordinates and retain detection masks
    normalized_features = np.concatenate(
        [
            normalized_left.reshape(
                frame_count, 42
            ),

            normalized_right.reshape(
                frame_count, 42
            ),

            normalized_pose.reshape(
                frame_count, 12
            ),

            original_presence.astype(
                np.float32
            ),

            interpolation_mask.astype(
                np.float32
            ),

            pose_validity.astype(
                np.float32
            )
        ],
        axis=1
    ).astype(np.float32)

    # Validate normalized output
    if normalized_features.shape != (
        frame_count,
        OUTPUT_FEATURE_COUNT
    ):

        raise ValueError(
            "Unexpected normalized feature shape"
        )

    if not np.isfinite(
        normalized_features
    ).all():

        raise ValueError(
            "Non-finite normalized coordinates"
        )

    # Calculate quality statistics
    shoulder_coverage = float(
        valid_reference.mean()
    )

    estimated_reference_frames = int(
        (~valid_reference).sum()
    )

    max_absolute_coordinate = float(
        np.abs(
            normalized_features[:, :96]
        ).max()
    )

    # Check whether valid shoulder midpoints
    # are centered around zero
    normalized_shoulder_centers = (
        normalized_pose[valid_reference, 0]
        + normalized_pose[valid_reference, 1]
    ) / 2

    maximum_center_error = float(
        np.abs(
            normalized_shoulder_centers
        ).max()
    )

    # Preserve existing review warnings
    warnings = []

    if row["status"] == "review_required":

        warnings.append(
            "Source sequence requires review"
        )

    if shoulder_coverage < MIN_SHOULDER_COVERAGE:

        warnings.append(
            "Low shoulder reference coverage"
        )

    if max_absolute_coordinate > 10:

        warnings.append(
            "Unusually large normalized coordinates"
        )

    if maximum_center_error > 0.0001:

        warnings.append(
            "Shoulder centering check failed"
        )

    status = (
        "review_required"
        if warnings
        else "normalized"
    )

    # Create output folder
    sign_folder = (
        NORMALIZED_DIR
        / row["gloss"].replace(" ", "_")
    )

    sign_folder.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        sign_folder / f"{row['video_id']}.npz"
    )

    # Save normalized sequence
    np.savez_compressed(
        output_path,

        features=normalized_features,

        timestamps_ms=timestamps,

        gloss=str(row["gloss"]),

        video_id=str(row["video_id"]),

        signer_id=str(row["signer_id"]),

        original_split=str(
            row["original_split"]
        ),

        original_hand_presence=(
            original_presence.astype(np.uint8)
        ),

        interpolation_mask=(
            interpolation_mask.astype(np.uint8)
        ),

        effective_hand_presence=(
            effective_presence.astype(np.uint8)
        ),

        pose_validity=(
            pose_validity.astype(np.uint8)
        ),

        reference_validity=(
            valid_reference.astype(np.uint8)
        ),

        reference_centers=reference_centers,

        reference_scale=np.float32(
            reference_scale
        ),

        video_width=np.int32(width),

        video_height=np.int32(height),

        aspect_ratio=np.float32(
            aspect_ratio
        ),

        normalization_version="1.0"
    )

    return {
        "gloss": row["gloss"],

        "video_id": row["video_id"],

        "signer_id": row["signer_id"],

        "original_split": row["original_split"],

        "total_frames": frame_count,

        "input_features": INPUT_FEATURE_COUNT,

        "output_features": OUTPUT_FEATURE_COUNT,

        "video_width": width,

        "video_height": height,

        "aspect_ratio": round(
            aspect_ratio, 4
        ),

        "reference_shoulder_width": round(
            reference_scale, 6
        ),

        "shoulder_reference_coverage_percent": round(
            shoulder_coverage * 100, 2
        ),

        "estimated_reference_frames":
            estimated_reference_frames,

        "maximum_absolute_coordinate": round(
            max_absolute_coordinate, 6
        ),

        "maximum_shoulder_center_error":
            maximum_center_error,

        "status": status,

        "warning": "; ".join(warnings),

        "normalized_path": str(
            output_path.relative_to(PROJECT_ROOT)
        )
    }


print("=" * 65)
print("CUEIN - SPATIAL NORMALIZATION")
print("=" * 65)

print(f"\nAvailable sequences: {len(videos)}")

print(
    f"Input features per frame: "
    f"{INPUT_FEATURE_COUNT}"
)

print(
    f"Output features per frame: "
    f"{OUTPUT_FEATURE_COUNT}"
)

results = []


# Process all cleaned sequences
for index, row in videos.iterrows():

    print(
        f"\n[{index + 1}/{len(videos)}] "
        f"{row['gloss'].upper()} | "
        f"Video {row['video_id']}"
    )

    try:

        result = normalize_sequence(row)

        print(
            f"Frames preserved: "
            f"{result['total_frames']}"
        )

        print(
            f"Output shape: "
            f"({result['total_frames']}, "
            f"{result['output_features']})"
        )

        print(
            f"Video resolution: "
            f"{result['video_width']} x "
            f"{result['video_height']}"
        )

        print(
            f"Reference shoulder width: "
            f"{result['reference_shoulder_width']}"
        )

        print(
            f"Shoulder reference coverage: "
            f"{result['shoulder_reference_coverage_percent']}%"
        )

        print(
            f"Estimated reference frames: "
            f"{result['estimated_reference_frames']}"
        )

        print(
            f"Maximum absolute coordinate: "
            f"{result['maximum_absolute_coordinate']}"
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


# Save normalization report
summary = pd.DataFrame(results)

report_path = (
    PROCESSED_DIR
    / "spatial_normalization_report.csv"
)

summary.to_csv(
    report_path,
    index=False
)


# Save feature schema and configuration
configuration = {
    "version": "1.0",

    "input_features_per_frame": 158,

    "output_features_per_frame": 106,

    "coordinate_dimensions": ["x", "y"],

    "aspect_ratio_correction": True,

    "reference_position": "Shoulder midpoint",

    "reference_scale": "Median shoulder width",

    "missing_reference_method": (
        "Timestamp interpolation with "
        "nearest valid reference at boundaries"
    ),

    "missing_coordinates": 0,

    "depth_coordinates_included": False,

    "minimum_shoulder_width":
        MIN_SHOULDER_WIDTH,

    "minimum_shoulder_coverage":
        MIN_SHOULDER_COVERAGE,

    "feature_schema": {
        "left_hand_xy": [0, 42],
        "right_hand_xy": [42, 84],
        "upper_body_xy": [84, 96],
        "original_hand_presence": [96, 98],
        "hand_interpolation_mask": [98, 100],
        "pose_validity": [100, 106]
    },

    "hand_order": ["Left", "Right"],

    "pose_landmark_order": [
        11, 12, 13, 14, 15, 16
    ],

    "feature_ranges_end_exclusive": True,

    "original_sequences_preserved": True
}

with open(
    NORMALIZED_DIR
    / "spatial_normalization_config.json",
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
print("SPATIAL NORMALIZATION SUMMARY")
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
        f"Total frames preserved: "
        f"{int(successful['total_frames'].sum())}"
    )

    print(
        f"Features per frame: "
        f"{OUTPUT_FEATURE_COUNT}"
    )

    print("\nSEQUENCES PER SIGN")

    print(
        successful["gloss"]
        .value_counts()
        .to_string()
    )

    print("\nSHOULDER REFERENCE QUALITY")

    print(
        f"Average shoulder reference coverage: "
        f"{successful['shoulder_reference_coverage_percent'].mean():.2f}%"
    )

    print(
        f"Total estimated reference frames: "
        f"{int(successful['estimated_reference_frames'].sum())}"
    )

    print(
        f"Maximum shoulder center error: "
        f"{successful['maximum_shoulder_center_error'].max():.8f}"
    )

    print("\nNORMALIZED COORDINATE STATISTICS")

    print(
        successful[
            "maximum_absolute_coordinate"
        ].describe().round(4).to_string()
    )

    print("\nSEQUENCE LENGTH STATISTICS")

    print(
        successful[
            "total_frames"
        ].describe().round(2).to_string()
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

print(f"Normalized dataset: {NORMALIZED_DIR}")

print("\nSPATIAL NORMALIZATION COMPLETED")
