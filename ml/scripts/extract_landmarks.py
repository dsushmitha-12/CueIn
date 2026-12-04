
import json
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd

from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

LANDMARK_DIR = PROJECT_ROOT / "data" / "landmarks"

MODEL_DIR = (
    PROJECT_ROOT / "ml" / "models" / "mediapipe"
)

HAND_MODEL = MODEL_DIR / "hand_landmarker.task"

POSE_MODEL = MODEL_DIR / "pose_landmarker_lite.task"

LANDMARK_DIR.mkdir(parents=True, exist_ok=True)


# Feature configuration
UPPER_BODY_POINTS = [11, 12, 13, 14, 15, 16]

FEATURE_COUNT = 158

VISIBILITY_THRESHOLD = 0.6

FRAME_MARGIN = 0.02


# Load video reports
validation = pd.read_csv(
    PROCESSED_DIR / "video_validation_report.csv",
    dtype={"video_id": str}
)

reviews = pd.read_csv(
    PROCESSED_DIR / "video_manual_review.csv",
    dtype={"video_id": str}
)

approved_ids = set(
    reviews.loc[
        reviews["review_status"] == "approved",
        "video_id"
    ]
)

videos = validation[
    validation["video_id"].isin(approved_ids)
    & validation["status"].isin(
        ["passed", "review_required"]
    )
].reset_index(drop=True)

if videos.empty:
    raise ValueError("No approved videos found")


# Configure MediaPipe models
hand_options = vision.HandLandmarkerOptions(
    base_options=python.BaseOptions(
        model_asset_path=str(HAND_MODEL)
    ),
    running_mode=vision.RunningMode.VIDEO,
    num_hands=2,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5
)

pose_options = vision.PoseLandmarkerOptions(
    base_options=python.BaseOptions(
        model_asset_path=str(POSE_MODEL)
    ),
    running_mode=vision.RunningMode.VIDEO,
    num_poses=1,
    min_pose_detection_confidence=0.5,
    min_pose_presence_confidence=0.5,
    min_tracking_confidence=0.5,
    output_segmentation_masks=False
)


# Convert one frame into 158 numerical features
def build_features(hand_results, pose_results):

    left_hand = np.zeros(
        (21, 3), dtype=np.float32
    )

    right_hand = np.zeros(
        (21, 3), dtype=np.float32
    )

    upper_body = np.zeros(
        (6, 3), dtype=np.float32
    )

    pose_visibility = np.zeros(
        6, dtype=np.float32
    )

    pose_validity = np.zeros(
        6, dtype=np.float32
    )

    hand_presence = np.zeros(
        2, dtype=np.float32
    )

    best_scores = {
        "Left": -1.0,
        "Right": -1.0
    }

    # Extract hand coordinates
    for index, landmarks in enumerate(
        hand_results.hand_landmarks
    ):

        if index >= len(hand_results.handedness):
            continue

        categories = hand_results.handedness[index]

        if not categories:
            continue

        category = categories[0]

        side = category.category_name

        score = float(category.score)

        if side not in best_scores:
            continue

        if score <= best_scores[side]:
            continue

        coordinates = np.array(
            [
                [point.x, point.y, point.z]
                for point in landmarks
            ],
            dtype=np.float32
        )

        if coordinates.shape != (21, 3):
            continue

        if not np.isfinite(coordinates).all():
            continue

        best_scores[side] = score

        if side == "Left":

            left_hand = coordinates
            hand_presence[0] = 1

        elif side == "Right":

            right_hand = coordinates
            hand_presence[1] = 1

    # Extract selected upper-body coordinates
    if pose_results.pose_landmarks:

        landmarks = pose_results.pose_landmarks[0]

        for position, index in enumerate(
            UPPER_BODY_POINTS
        ):

            point = landmarks[index]

            visibility = float(
                point.visibility or 0
            )

            coordinates = np.array(
                [point.x, point.y, point.z],
                dtype=np.float32
            )

            if not np.isfinite(coordinates).all():
                continue

            if not np.isfinite(visibility):
                continue

            pose_visibility[position] = visibility

            valid = (
                visibility >= VISIBILITY_THRESHOLD
                and FRAME_MARGIN <= point.x
                <= 1 - FRAME_MARGIN
                and FRAME_MARGIN <= point.y
                <= 1 - FRAME_MARGIN
            )

            if valid:

                upper_body[position] = coordinates

                pose_validity[position] = 1

    # Combine all features in a fixed order
    features = np.concatenate([
        left_hand.flatten(),
        right_hand.flatten(),
        upper_body.flatten(),
        pose_visibility,
        hand_presence,
        pose_validity
    ]).astype(np.float32)

    if features.shape != (FEATURE_COUNT,):
        raise ValueError(
            f"Unexpected feature shape: {features.shape}"
        )

    return features, hand_presence, pose_validity


# Process a complete signing segment
def extract_video(row):

    video_path = PROJECT_ROOT / row["file_path"]

    fps = float(row["fps"])

    start_frame = int(
        row["segment_start_frame"]
    )

    end_frame = int(
        row["segment_end_exclusive"]
    )

    expected_frames = end_frame - start_frame

    capture = cv2.VideoCapture(str(video_path))

    if not capture.isOpened():

        capture.release()

        raise ValueError("Could not open video")

    sequences = []

    timestamps = []

    frames_with_hands = 0
    frames_with_two_hands = 0
    frames_with_shoulders = 0
    frames_with_all_pose_points = 0

    last_timestamp = -1

    try:

        capture.set(
            cv2.CAP_PROP_POS_FRAMES,
            start_frame
        )

        # Create fresh detectors for each video
        # to avoid carrying tracking state between signers.
        with (
            vision.HandLandmarker.create_from_options(
                hand_options
            ) as hand_detector,

            vision.PoseLandmarker.create_from_options(
                pose_options
            ) as pose_detector
        ):

            for frame_index in range(
                start_frame,
                end_frame
            ):

                success, frame = capture.read()

                if not success or frame is None:
                    break

                relative_frame = (
                    frame_index - start_frame
                )

                timestamp_ms = round(
                    relative_frame * 1000 / fps
                )

                timestamp_ms = max(
                    timestamp_ms,
                    last_timestamp + 1
                )

                last_timestamp = timestamp_ms

                rgb_frame = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2RGB
                )

                mp_image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=rgb_frame
                )

                hand_results = (
                    hand_detector.detect_for_video(
                        mp_image,
                        timestamp_ms
                    )
                )

                pose_results = (
                    pose_detector.detect_for_video(
                        mp_image,
                        timestamp_ms
                    )
                )

                features, hands, pose = build_features(
                    hand_results,
                    pose_results
                )

                sequences.append(features)

                timestamps.append(timestamp_ms)

                if hands.sum() >= 1:
                    frames_with_hands += 1

                if hands.sum() == 2:
                    frames_with_two_hands += 1

                if pose[0] == 1 and pose[1] == 1:
                    frames_with_shoulders += 1

                if pose.sum() == 6:
                    frames_with_all_pose_points += 1

    finally:

        capture.release()

    if not sequences:
        raise ValueError("No frames extracted")

    sequence = np.stack(sequences)

    total_frames = len(sequence)

    if not np.isfinite(sequence).all():
        raise ValueError("Non-finite feature values")

    hand_coverage = (
        frames_with_hands / total_frames
    )

    shoulder_coverage = (
        frames_with_shoulders / total_frames
    )

    warnings = []

    if total_frames != expected_frames:
        warnings.append("Incomplete frame extraction")

    if hand_coverage < 0.7:
        warnings.append("Low hand detection coverage")

    if shoulder_coverage < 0.7:
        warnings.append("Low shoulder detection coverage")

    status = (
        "review_required"
        if warnings
        else "extracted"
    )

    # Save one sequence per video
    sign_folder = (
        LANDMARK_DIR
        / row["gloss"].replace(" ", "_")
    )

    sign_folder.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        sign_folder / f"{row['video_id']}.npz"
    )

    np.savez_compressed(
        output_path,
        features=sequence,
        timestamps_ms=np.array(
            timestamps,
            dtype=np.int64
        ),
        gloss=str(row["gloss"]),
        video_id=str(row["video_id"]),
        signer_id=str(row["signer_id"]),
        fps=np.float32(fps),
        width=np.int32(row["width"]),
        height=np.int32(row["height"]),
        schema_version="1.0"
    )

    return {
        "gloss": row["gloss"],
        "video_id": row["video_id"],
        "signer_id": row["signer_id"],
        "original_split": row["original_split"],
        "expected_frames": expected_frames,
        "extracted_frames": total_frames,
        "features_per_frame": sequence.shape[1],
        "frames_with_hands": frames_with_hands,
        "frames_with_two_hands": frames_with_two_hands,
        "frames_with_shoulders": frames_with_shoulders,
        "frames_with_all_pose_points":
            frames_with_all_pose_points,
        "hand_coverage_percent": round(
            hand_coverage * 100, 2
        ),
        "shoulder_coverage_percent": round(
            shoulder_coverage * 100, 2
        ),
        "status": status,
        "warning": "; ".join(warnings),
        "landmark_path": str(
            output_path.relative_to(PROJECT_ROOT)
        )
    }


# Save the feature schema
schema = {
    "version": "1.0",
    "features_per_frame": FEATURE_COUNT,
    "coordinate_type": "MediaPipe image landmarks",
    "input_mirrored": False,
    "upper_body_indices": UPPER_BODY_POINTS,
    "visibility_threshold": VISIBILITY_THRESHOLD,
    "frame_margin": FRAME_MARGIN,
    "feature_ranges": {
        "left_hand": [0, 63],
        "right_hand": [63, 126],
        "upper_body": [126, 144],
        "pose_visibility": [144, 150],
        "hand_presence": [150, 152],
        "pose_validity": [152, 158]
    },
    "range_convention": "start inclusive, end exclusive",
    "hand_presence_order": ["Left", "Right"]
}

with open(
    LANDMARK_DIR / "feature_schema.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(schema, file, indent=4)


print("=" * 65)
print("CUEIN - LANDMARK SEQUENCE EXTRACTION")
print("=" * 65)

print(f"\nApproved videos: {len(videos)}")
print(f"Features per frame: {FEATURE_COUNT}")

results = []

report_path = (
    PROCESSED_DIR / "landmark_extraction_report.csv"
)


# Process all approved videos
for index, row in videos.iterrows():

    print(
        f"\n[{index + 1}/{len(videos)}] "
        f"{row['gloss'].upper()} | "
        f"Video {row['video_id']}",
        flush=True
    )

    try:

        result = extract_video(row)

        print(
            f"Extracted frames: "
            f"{result['extracted_frames']}"
        )

        print(
            f"Sequence shape: "
            f"({result['extracted_frames']}, "
            f"{FEATURE_COUNT})"
        )

        print(
            f"Hand coverage: "
            f"{result['hand_coverage_percent']}%"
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

        print(f"Extraction failed: {error}")

    results.append(result)

    # Save progress after every video
    pd.DataFrame(results).to_csv(
        report_path,
        index=False
    )


# Final extraction summary
report = pd.DataFrame(results)

print("\n" + "=" * 65)
print("LANDMARK EXTRACTION SUMMARY")
print("=" * 65)

print(f"\nTotal videos processed: {len(report)}")

print("\nEXTRACTION STATUS")

print(
    report["status"]
    .value_counts()
    .to_string()
)

print("\nEXTRACTION STATUS PER SIGN")

print(
    pd.crosstab(
        report["gloss"],
        report["status"]
    ).to_string()
)

successful = report[
    report["status"].isin(
        ["extracted", "review_required"]
    )
]

if not successful.empty:

    total_frames = int(
        successful["extracted_frames"].sum()
    )

    print(f"\nSaved sequences: {len(successful)}")

    print(f"Total extracted frames: {total_frames}")

    print(f"Features per frame: {FEATURE_COUNT}")

    print(
        f"Total feature values: "
        f"{total_frames * FEATURE_COUNT:,}"
    )

    print("\nAVERAGE DETECTION COVERAGE PER SIGN")

    print(
        successful.groupby("gloss")[
            [
                "hand_coverage_percent",
                "shoulder_coverage_percent"
            ]
        ].mean().round(2).to_string()
    )

attention = report[
    report["status"] != "extracted"
]

if not attention.empty:

    print("\nVIDEOS REQUIRING ATTENTION")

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

print(f"\nExtraction report: {report_path}")

print(f"Landmark dataset: {LANDMARK_DIR}")

print("\nLANDMARK EXTRACTION COMPLETED")
