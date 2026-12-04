
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

EXTRACTION_PATH = (
    PROCESSED_DIR / "landmark_extraction_report.csv"
)

VALIDATION_PATH = (
    PROCESSED_DIR / "video_validation_report.csv"
)

WINDOW_NAME = "CueIn - Landmark Inspector"

PANEL_WIDTH = 600
PANEL_HEIGHT = 380
INFO_HEIGHT = 155


# Landmark connections
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]

POSE_CONNECTIONS = [
    (0, 1),
    (0, 2),
    (2, 4),
    (1, 3),
    (3, 5),
]


# Load extraction and validation reports
extraction = pd.read_csv(
    EXTRACTION_PATH,
    dtype={"video_id": str}
)

validation = pd.read_csv(
    VALIDATION_PATH,
    dtype={"video_id": str}
)

videos = extraction[
    extraction["status"].isin(
        ["extracted", "review_required"]
    )
].merge(
    validation[
        [
            "video_id",
            "file_path",
            "segment_start_frame",
            "segment_end_exclusive",
        ]
    ],
    on="video_id",
    how="inner"
)

# Inspect the lowest-coverage videos first
videos = videos.sort_values(
    "hand_coverage_percent"
).reset_index(drop=True)

if videos.empty:
    raise ValueError("No landmark sequences found")


def draw_text(
    image,
    text,
    position,
    color=(255, 255, 255),
    scale=0.6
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


def resize_panel(frame):

    height, width = frame.shape[:2]

    scale = min(
        PANEL_WIDTH / width,
        PANEL_HEIGHT / height
    )

    new_width = max(1, int(width * scale))
    new_height = max(1, int(height * scale))

    resized = cv2.resize(
        frame,
        (new_width, new_height)
    )

    panel = np.zeros(
        (PANEL_HEIGHT, PANEL_WIDTH, 3),
        dtype=np.uint8
    )

    x = (PANEL_WIDTH - new_width) // 2
    y = (PANEL_HEIGHT - new_height) // 2

    panel[
        y:y + new_height,
        x:x + new_width
    ] = resized

    return panel


# Reconstruct landmarks from saved features
def draw_landmarks(image, features):

    height, width = image.shape[:2]

    left_hand = features[0:63].reshape(21, 3)

    right_hand = features[63:126].reshape(21, 3)

    pose = features[126:144].reshape(6, 3)

    hand_presence = features[150:152]

    pose_validity = features[152:158]

    def pixel(point):

        return (
            int(point[0] * width),
            int(point[1] * height)
        )

    # Draw upper-body connections
    for first, second in POSE_CONNECTIONS:

        if (
            pose_validity[first] == 1
            and pose_validity[second] == 1
        ):

            cv2.line(
                image,
                pixel(pose[first]),
                pixel(pose[second]),
                (248, 189, 56),
                3
            )

    # Draw valid upper-body points
    for index, point in enumerate(pose):

        if pose_validity[index] == 1:

            cv2.circle(
                image,
                pixel(point),
                5,
                (21, 204, 250),
                -1
            )

    # Draw left and right hands
    for hand_index, hand in enumerate(
        [left_hand, right_hand]
    ):

        if hand_presence[hand_index] != 1:
            continue

        for first, second in HAND_CONNECTIONS:

            cv2.line(
                image,
                pixel(hand[first]),
                pixel(hand[second]),
                (136, 255, 0),
                2
            )

        for point in hand:

            cv2.circle(
                image,
                pixel(point),
                3,
                (68, 68, 255),
                -1
            )

    return image


def inspect_video(row, index, total):

    landmark_path = (
        PROJECT_ROOT / row["landmark_path"]
    )

    video_path = (
        PROJECT_ROOT / row["file_path"]
    )

    # Load saved numerical sequence
    with np.load(
        landmark_path,
        allow_pickle=False
    ) as data:

        features = data["features"]

        timestamps = data["timestamps_ms"]

        fps = float(data["fps"])

    if (
        features.ndim != 2
        or features.shape[1] != 158
        or len(features) == 0
    ):
        raise ValueError(
            "Invalid landmark sequence shape"
        )

    if not np.isfinite(features).all():
        raise ValueError(
            "Invalid numerical feature values"
        )

    if len(timestamps) != len(features):
        raise ValueError(
            "Timestamp and feature counts differ"
        )

    capture = cv2.VideoCapture(
        str(video_path)
    )

    if not capture.isOpened():

        capture.release()

        raise ValueError(
            "Could not open original video"
        )

    start_frame = int(
        row["segment_start_frame"]
    )

    capture.set(
        cv2.CAP_PROP_POS_FRAMES,
        start_frame
    )

    frame_index = 0
    current_index = 0

    current_frame = None

    paused = False

    playback_speed = 1.0

    try:

        while True:

            started = time.perf_counter()

            if not paused or current_frame is None:

                if frame_index >= len(features):

                    capture.set(
                        cv2.CAP_PROP_POS_FRAMES,
                        start_frame
                    )

                    frame_index = 0

                success, frame = capture.read()

                if not success or frame is None:

                    raise ValueError(
                        "Original video frame could not be read"
                    )

                current_frame = frame

                current_index = frame_index

                frame_index += 1

            current_features = features[
                current_index
            ]

            # Original video with saved landmarks
            original = draw_landmarks(
                current_frame.copy(),
                current_features
            )

            # Reconstruct landmarks on blank background
            skeleton = np.full_like(
                current_frame,
                (40, 32, 24)
            )

            skeleton = draw_landmarks(
                skeleton,
                current_features
            )

            left_panel = resize_panel(original)

            right_panel = resize_panel(skeleton)

            draw_text(
                left_panel,
                "Original video + saved landmarks",
                (15, 25)
            )

            draw_text(
                right_panel,
                "Numerical landmark reconstruction",
                (15, 25)
            )

            combined = np.hstack(
                [left_panel, right_panel]
            )

            info = np.full(
                (
                    INFO_HEIGHT,
                    PANEL_WIDTH * 2,
                    3
                ),
                (35, 30, 25),
                dtype=np.uint8
            )

            left_present = bool(
                current_features[150]
            )

            right_present = bool(
                current_features[151]
            )

            pose_count = int(
                current_features[152:158].sum()
            )

            draw_text(
                info,
                f"CUEIN LANDMARK INSPECTOR | "
                f"{index + 1}/{total} | "
                f"{row['gloss'].upper()} | "
                f"ID: {row['video_id']}",
                (15, 25),
                (255, 200, 100)
            )

            draw_text(
                info,
                f"Frame: {current_index + 1}/"
                f"{len(features)} | "
                f"Time: "
                f"{timestamps[current_index] / 1000:.2f}s",
                (15, 50)
            )

            draw_text(
                info,
                f"Left hand: "
                f"{'DETECTED' if left_present else 'MISSING'}"
                f" | Right hand: "
                f"{'DETECTED' if right_present else 'MISSING'}"
                f" | Pose: {pose_count}/6",
                (15, 75),
                (
                    (80, 230, 80)
                    if left_present or right_present
                    else (80, 80, 255)
                )
            )

            draw_text(
                info,
                f"Hand coverage: "
                f"{row['hand_coverage_percent']:.2f}%"
                f" | Shoulder coverage: "
                f"{row['shoulder_coverage_percent']:.2f}%"
                f" | Status: {row['status']}",
                (15, 100)
            )

            draw_text(
                info,
                f"Speed: {playback_speed}x | "
                f"{'PAUSED' if paused else 'PLAYING'}",
                (15, 123),
                (0, 220, 255)
            )

            draw_text(
                info,
                "SPACE: Pause | N: Next | P: Previous | "
                "R: Replay | S: Slow motion | Q: Quit",
                (15, 145),
                scale=0.55
            )

            display = np.vstack(
                [combined, info]
            )

            cv2.imshow(
                WINDOW_NAME,
                display
            )

            elapsed = (
                time.perf_counter() - started
            )

            frame_delay = (
                1 / (fps * playback_speed)
            )

            delay = max(
                1,
                int(
                    (frame_delay - elapsed) * 1000
                )
            )

            key = cv2.waitKey(delay) & 0xFF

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

                capture.set(
                    cv2.CAP_PROP_POS_FRAMES,
                    start_frame
                )

                frame_index = 0

                current_frame = None

                paused = False

            if cv2.getWindowProperty(
                WINDOW_NAME,
                cv2.WND_PROP_VISIBLE
            ) < 1:

                return "quit"

    finally:

        capture.release()


print("=" * 65)
print("CUEIN - LANDMARK INSPECTOR")
print("=" * 65)

print(f"\nAvailable sequences: {len(videos)}")

print("\nLOWEST HAND COVERAGE VIDEOS")

print(
    videos[
        [
            "gloss",
            "video_id",
            "hand_coverage_percent",
            "shoulder_coverage_percent",
            "status",
        ]
    ].head(10).to_string(index=False)
)

print("\nVideos are ordered from lowest to highest hand coverage.")

index = 0

try:

    while True:

        row = videos.iloc[index]

        print(
            f"\nInspecting [{index + 1}/{len(videos)}] "
            f"{row['gloss'].upper()} | "
            f"{row['video_id']}"
        )

        decision = inspect_video(
            row,
            index,
            len(videos)
        )

        if decision == "quit":
            break

        if decision == "next":

            index = (
                index + 1
            ) % len(videos)

        elif decision == "previous":

            index = (
                index - 1
            ) % len(videos)

finally:

    cv2.destroyAllWindows()

print("\nLANDMARK INSPECTION SESSION COMPLETED")
