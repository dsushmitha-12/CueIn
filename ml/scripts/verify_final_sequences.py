
import json
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

TEMPORAL_REPORT = (
    PROCESSED_DIR / "temporal_normalization_report.csv"
)

SPATIAL_REPORT = (
    PROCESSED_DIR / "spatial_normalization_report.csv"
)

REVIEW_REPORT = (
    PROCESSED_DIR / "final_sequence_review.csv"
)

AUDIT_REPORT = (
    PROCESSED_DIR / "final_sequence_audit.csv"
)


# Configuration
TARGET_FRAMES = 32
FEATURE_COUNT = 106

PANEL_WIDTH = 550
PANEL_HEIGHT = 450
INFO_HEIGHT = 175

DRAW_SCALE = 140

WINDOW_NAME = "CueIn - Final Sequence Verification"


# Hand connections
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17)
]

POSE_CONNECTIONS = [
    (0, 1),
    (0, 2),
    (2, 4),
    (1, 3),
    (3, 5)
]


# Load reports
temporal = pd.read_csv(
    TEMPORAL_REPORT,
    dtype={
        "video_id": str,
        "signer_id": str
    }
)

spatial = pd.read_csv(
    SPATIAL_REPORT,
    dtype={"video_id": str}
)

videos = temporal[
    temporal["status"].isin(
        ["normalized", "review_required"]
    )
].merge(
    spatial[
        ["video_id", "normalized_path"]
    ],
    on="video_id",
    how="left",
    validate="one_to_one"
)

# Review flagged sequences first
videos["review_priority"] = (
    videos["status"] == "review_required"
).astype(int)

videos = videos.sort_values(
    ["review_priority", "gloss", "video_id"],
    ascending=[False, True, True]
).reset_index(drop=True)


# Load an individual sequence
def load_sequence(path):

    with np.load(
        PROJECT_ROOT / path,
        allow_pickle=False
    ) as data:

        return {
            key: data[key].copy()
            for key in data.files
        }


# Validate feature arrays and masks
def validate_sequence(data, fixed_length=False):

    features = data["features"]

    timestamps = data["timestamps_ms"]

    if (
        features.ndim != 2
        or features.shape[1] != FEATURE_COUNT
        or len(features) < 2
    ):

        raise ValueError("Invalid feature shape")

    if fixed_length and features.shape != (
        TARGET_FRAMES,
        FEATURE_COUNT
    ):

        raise ValueError("Incorrect final sequence shape")

    if not np.isfinite(features).all():

        raise ValueError("Non-finite feature values")

    if timestamps.shape != (len(features),):

        raise ValueError("Invalid timestamp shape")

    if not np.isfinite(timestamps).all():

        raise ValueError("Non-finite timestamps")

    if np.any(np.diff(timestamps) <= 0):

        raise ValueError("Invalid timestamp order")

    original = data["original_hand_presence"]

    interpolated = data["interpolation_mask"]

    effective = data["effective_hand_presence"]

    pose = data["pose_validity"]

    for mask, columns in [
        (original, 2),
        (interpolated, 2),
        (effective, 2),
        (pose, 6)
    ]:

        if mask.shape != (
            len(features), columns
        ):

            raise ValueError("Invalid mask shape")

        if not np.isin(mask, [0, 1]).all():

            raise ValueError("Non-binary mask values")

    original = original.astype(bool)

    interpolated = interpolated.astype(bool)

    effective = effective.astype(bool)

    pose = pose.astype(bool)

    if np.any(original & interpolated):

        raise ValueError("Overlapping hand masks")

    if not np.array_equal(
        effective,
        original | interpolated
    ):

        raise ValueError("Inconsistent effective masks")

    if not np.array_equal(
        features[:, 96:98],
        original.astype(np.float32)
    ):

        raise ValueError("Original hand mask mismatch")

    if not np.array_equal(
        features[:, 98:100],
        interpolated.astype(np.float32)
    ):

        raise ValueError("Interpolation mask mismatch")

    if not np.array_equal(
        features[:, 100:106],
        pose.astype(np.float32)
    ):

        raise ValueError("Pose mask mismatch")

    # Missing coordinates must remain zero
    if np.any(
        features[~effective[:, 0], 0:42] != 0
    ):

        raise ValueError("Invalid missing left-hand values")

    if np.any(
        features[~effective[:, 1], 42:84] != 0
    ):

        raise ValueError("Invalid missing right-hand values")

    pose_coordinates = features[
        :, 84:96
    ].reshape(len(features), 6, 2)

    if np.any(
        pose_coordinates[~pose] != 0
    ):

        raise ValueError("Invalid missing pose values")

    return True


# Automated audit
def audit_all_sequences():

    results = []

    for _, row in videos.iterrows():

        try:

            source = load_sequence(
                row["normalized_path"]
            )

            final = load_sequence(
                row["temporal_path"]
            )

            validate_sequence(source)

            validate_sequence(
                final,
                fixed_length=True
            )

            for key in [
                "gloss",
                "video_id",
                "signer_id"
            ]:

                if str(final[key].item()) != str(row[key]):

                    raise ValueError(
                        f"Metadata mismatch: {key}"
                    )

                if str(source[key].item()) != str(row[key]):

                    raise ValueError(
                        f"Source metadata mismatch: {key}"
                    )

            # Verify source-frame mapping
            left = final["source_left_indices"]

            right = final["source_right_indices"]

            nearest = final["source_nearest_indices"]

            alpha = final["source_interpolation_weights"]

            for indices in [
                left, right, nearest
            ]:

                if indices.shape != (TARGET_FRAMES,):

                    raise ValueError(
                        "Invalid source index shape"
                    )

                if not np.issubdtype(
                    indices.dtype,
                    np.integer
                ):

                    raise ValueError(
                        "Non-integer source indices"
                    )

                if (
                    np.any(indices < 0)
                    or np.any(
                        indices >= len(source["features"])
                    )
                ):

                    raise ValueError(
                        "Source index out of bounds"
                    )

            if np.any(left > right):

                raise ValueError("Invalid frame ordering")

            if np.any(np.diff(nearest) < 0):

                raise ValueError(
                    "Non-monotonic source frame mapping"
                )

            if (
                alpha.shape != (TARGET_FRAMES,)
                or not np.isfinite(alpha).all()
                or np.any(alpha < 0)
                or np.any(alpha > 1)
            ):

                raise ValueError(
                    "Invalid interpolation weights"
                )

            source_duration = float(
                source["timestamps_ms"][-1]
                - source["timestamps_ms"][0]
            )

            final_duration = float(
                final["timestamps_ms"][-1]
                - final["timestamps_ms"][0]
            )

            if not np.isclose(
                source_duration,
                final_duration,
                atol=0.01
            ):

                raise ValueError(
                    "Sequence duration mismatch"
                )

            # Verify resampled masks
            for key in [
                "original_hand_presence",
                "interpolation_mask",
                "effective_hand_presence",
                "pose_validity",
                "reference_validity"
            ]:

                if not np.array_equal(
                    final[key],
                    source[key][nearest]
                ):

                    raise ValueError(
                        f"Resampled mask mismatch: {key}"
                    )

            result = {
                "gloss": row["gloss"],
                "video_id": row["video_id"],
                "signer_id": row["signer_id"],
                "source_frames": len(
                    source["features"]
                ),
                "final_frames": len(
                    final["features"]
                ),
                "features_per_frame": FEATURE_COUNT,
                "finite_values": True,
                "masks_valid": True,
                "duration_preserved": True,
                "audit_status": "passed",
                "error": ""
            }

        except Exception as error:

            result = {
                "gloss": row["gloss"],
                "video_id": row["video_id"],
                "signer_id": row["signer_id"],
                "audit_status": "failed",
                "error": str(error)
            }

        results.append(result)

    audit = pd.DataFrame(results)

    audit.to_csv(
        AUDIT_REPORT,
        index=False
    )

    return audit


# Drawing helpers
def draw_text(
    image,
    text,
    position,
    color=(255, 255, 255),
    scale=0.55
):

    cv2.putText(
        image,
        text,
        position,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        color,
        1,
        cv2.LINE_AA
    )


def pixel(point):

    return (
        int(PANEL_WIDTH / 2 + point[0] * DRAW_SCALE),
        int(180 + point[1] * DRAW_SCALE)
    )


# Draw normalized landmark skeleton
def draw_skeleton(data, frame_index, title):

    panel = np.full(
        (PANEL_HEIGHT, PANEL_WIDTH, 3),
        (40, 32, 24),
        dtype=np.uint8
    )

    features = data["features"][frame_index]

    original = data[
        "original_hand_presence"
    ][frame_index].astype(bool)

    interpolated = data[
        "interpolation_mask"
    ][frame_index].astype(bool)

    effective = data[
        "effective_hand_presence"
    ][frame_index].astype(bool)

    pose_validity = data[
        "pose_validity"
    ][frame_index].astype(bool)

    left_hand = features[
        0:42
    ].reshape(21, 2)

    right_hand = features[
        42:84
    ].reshape(21, 2)

    pose = features[
        84:96
    ].reshape(6, 2)

    # Draw body-relative reference axes
    cv2.line(
        panel,
        (PANEL_WIDTH // 2, 45),
        (PANEL_WIDTH // 2, PANEL_HEIGHT - 45),
        (75, 75, 75),
        1
    )

    cv2.line(
        panel,
        (25, 180),
        (PANEL_WIDTH - 25, 180),
        (75, 75, 75),
        1
    )

    # Draw upper-body landmarks
    for first, second in POSE_CONNECTIONS:

        if (
            pose_validity[first]
            and pose_validity[second]
        ):

            cv2.line(
                panel,
                pixel(pose[first]),
                pixel(pose[second]),
                (248, 189, 56),
                3
            )

    for index, point in enumerate(pose):

        if pose_validity[index]:

            cv2.circle(
                panel,
                pixel(point),
                5,
                (21, 204, 250),
                -1
            )

    # Draw hand landmarks
    for hand_index, hand in enumerate(
        [left_hand, right_hand]
    ):

        if not effective[hand_index]:

            continue

        if interpolated[hand_index]:

            color = (0, 165, 255)

        elif hand_index == 0:

            color = (255, 180, 80)

        else:

            color = (80, 230, 80)

        for first, second in HAND_CONNECTIONS:

            cv2.line(
                panel,
                pixel(hand[first]),
                pixel(hand[second]),
                color,
                2
            )

        for point in hand:

            cv2.circle(
                panel,
                pixel(point),
                3,
                color,
                -1
            )

    draw_text(
        panel,
        title,
        (15, 25),
        scale=0.65
    )

    draw_text(
        panel,
        f"Frame: {frame_index + 1}/"
        f"{len(data['features'])}",
        (15, 405)
    )

    draw_text(
        panel,
        f"Left: {int(effective[0])} | "
        f"Right: {int(effective[1])} | "
        f"Estimated hands: {int(interpolated.sum())}",
        (15, 430)
    )

    return panel


# Load previous manual review decisions
reviews = {}

if REVIEW_REPORT.exists():

    previous = pd.read_csv(
        REVIEW_REPORT,
        dtype={
            "video_id": str,
            "signer_id": str
        }
    )

    for _, row in previous.iterrows():

        reviews[row["video_id"]] = (
            row.to_dict()
        )


# Save decisions immediately
def save_review(row, decision):

    reviews[row["video_id"]] = {
        "gloss": row["gloss"],
        "video_id": row["video_id"],
        "signer_id": row["signer_id"],
        "source_status": row["status"],
        "visual_review_status": decision,
        "reviewed_shape": "32x106"
    }

    pd.DataFrame(
        list(reviews.values())
    ).to_csv(
        REVIEW_REPORT,
        index=False
    )


# Compare source and final sequences
def inspect_sequence(row, index, total):

    source = load_sequence(
        row["normalized_path"]
    )

    final = load_sequence(
        row["temporal_path"]
    )

    source_times = source["timestamps_ms"]

    final_times = final["timestamps_ms"]

    source_duration = float(
        source_times[-1] - source_times[0]
    )

    final_duration = float(
        final_times[-1] - final_times[0]
    )

    paused = False

    playback_speed = 1.0

    progress = 0.0

    previous_time = time.perf_counter()

    while True:

        current_time = time.perf_counter()

        elapsed = current_time - previous_time

        previous_time = current_time

        if not paused:

            progress += (
                elapsed
                * 1000
                * playback_speed
                / max(final_duration, 1)
            )

            if progress > 1:

                progress = 0.0

        # Find frames at the same relative time
        source_target = (
            source_times[0]
            + progress * source_duration
        )

        final_target = (
            final_times[0]
            + progress * final_duration
        )

        source_index = int(
            np.argmin(
                np.abs(
                    source_times - source_target
                )
            )
        )

        final_index = int(
            np.argmin(
                np.abs(
                    final_times - final_target
                )
            )
        )

        left_panel = draw_skeleton(
            source,
            source_index,
            "Spatially normalized sequence"
        )

        right_panel = draw_skeleton(
            final,
            final_index,
            "Final 32-frame sequence"
        )

        combined = np.hstack([
            left_panel,
            right_panel
        ])

        info = np.full(
            (
                INFO_HEIGHT,
                PANEL_WIDTH * 2,
                3
            ),
            (35, 30, 25),
            dtype=np.uint8
        )

        draw_text(
            info,
            f"CUEIN FINAL VERIFICATION | "
            f"{index + 1}/{total} | "
            f"{row['gloss'].upper()} | "
            f"ID: {row['video_id']}",
            (15, 25),
            (255, 200, 100),
            0.65
        )

        draw_text(
            info,
            f"Source: {len(source['features'])} frames"
            f" | Final: 32 frames"
            f" | Features: 106",
            (15, 50)
        )

        draw_text(
            info,
            f"Source status: {row['status']}"
            f" | Previous review: "
            f"{reviews.get(row['video_id'], {}).get('visual_review_status', 'pending')}",
            (15, 75)
        )

        draw_text(
            info,
            "Blue: Left hand | Green: Right hand "
            "| Orange: Gap-filled hand",
            (15, 100)
        )

        draw_text(
            info,
            f"Speed: {playback_speed}x | "
            f"{'PAUSED' if paused else 'PLAYING'}",
            (15, 125),
            (0, 220, 255)
        )

        draw_text(
            info,
            "A: Approve | U: Unsure | X: Reject "
            "| N: Next | P: Previous",
            (15, 148)
        )

        draw_text(
            info,
            "SPACE: Pause | S: Slow motion "
            "| R: Replay | Q: Save and quit",
            (15, 168)
        )

        display = np.vstack([
            combined,
            info
        ])

        cv2.imshow(
            WINDOW_NAME,
            display
        )

        key = cv2.waitKey(20) & 0xFF

        if key == ord("a"):

            save_review(
                row,
                "approved"
            )

            return "next"

        if key == ord("u"):

            save_review(
                row,
                "unsure"
            )

            return "next"

        if key == ord("x"):

            save_review(
                row,
                "rejected"
            )

            return "next"

        if key == ord("n"):

            return "next"

        if key == ord("p"):

            return "previous"

        if key == ord("q"):

            return "quit"

        if key == 32:

            paused = not paused

        if key == ord("s"):

            playback_speed = (
                0.5
                if playback_speed == 1.0
                else 1.0
            )

        if key == ord("r"):

            progress = 0.0

            paused = False

        if cv2.getWindowProperty(
            WINDOW_NAME,
            cv2.WND_PROP_VISIBLE
        ) < 1:

            return "quit"


# Main program
print("=" * 65)
print("CUEIN - FINAL SEQUENCE VERIFICATION")
print("=" * 65)

print(f"\nAvailable sequences: {len(videos)}")

print("\nRunning automated quality checks...")

audit = audit_all_sequences()

print("\nAUTOMATED AUDIT RESULTS")

print(
    audit["audit_status"]
    .value_counts()
    .to_string()
)

failed = audit[
    audit["audit_status"] == "failed"
]

if not failed.empty:

    print("\nFAILED SEQUENCES")

    print(
        failed[
            ["gloss", "video_id", "error"]
        ].to_string(index=False)
    )

    raise SystemExit(
        "\nResolve audit failures before visual review."
    )

print("\nAll automated checks passed.")

print(f"\nAudit report: {AUDIT_REPORT}")

print("\nStarting visual comparison...")

print("Review decisions are saved automatically.")

# Resume from first unreviewed sequence
pending_indices = [
    index
    for index, row in videos.iterrows()
    if row["video_id"] not in reviews
]

index = (
    pending_indices[0]
    if pending_indices
    else 0
)

try:

    while True:

        row = videos.iloc[index]

        print(
            f"\nReviewing [{index + 1}/{len(videos)}] "
            f"{row['gloss'].upper()} | "
            f"{row['video_id']}"
        )

        action = inspect_sequence(
            row,
            index,
            len(videos)
        )

        if action == "quit":

            break

        if action == "next":

            if index == len(videos) - 1:

                break

            index += 1

        elif action == "previous":

            index = max(
                0,
                index - 1
            )

finally:

    cv2.destroyAllWindows()


# Final review summary
print("\n" + "=" * 65)
print("FINAL SEQUENCE VERIFICATION SUMMARY")
print("=" * 65)

print(f"\nTotal sequences: {len(videos)}")

print(
    f"Automated checks passed: "
    f"{(audit['audit_status'] == 'passed').sum()}"
)

current_ids = set(
    videos["video_id"]
)

current_reviews = [
    review
    for video_id, review in reviews.items()
    if video_id in current_ids
]

print(
    f"Manually reviewed: "
    f"{len(current_reviews)}"
)

print(
    f"Pending manual review: "
    f"{len(videos) - len(current_reviews)}"
)

if current_reviews:

    review_summary = pd.DataFrame(
        current_reviews
    )

    print("\nVISUAL REVIEW RESULTS")

    print(
        review_summary["visual_review_status"]
        .value_counts()
        .to_string()
    )

    print("\nREVIEW RESULTS PER SIGN")

    print(
        pd.crosstab(
            review_summary["gloss"],
            review_summary["visual_review_status"]
        ).to_string()
    )

print(f"\nAutomated audit report: {AUDIT_REPORT}")

print(f"Manual review report: {REVIEW_REPORT}")

print("\nFINAL SEQUENCE VERIFICATION SESSION COMPLETED")
