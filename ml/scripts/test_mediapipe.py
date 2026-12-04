
from pathlib import Path

import cv2
import mediapipe as mp
import pandas as pd

from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_DIR = (
    PROJECT_ROOT / "ml" / "models" / "mediapipe"
)

REVIEW_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "video_manual_review.csv"
)

VALIDATION_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "video_validation_report.csv"
)

HAND_MODEL = MODEL_DIR / "hand_landmarker.task"

POSE_MODEL = MODEL_DIR / "pose_landmarker_lite.task"


# Selected upper-body landmarks
UPPER_BODY_POINTS = [11, 12, 13, 14, 15, 16]

UPPER_BODY_CONNECTIONS = [
    (11, 12),
    (11, 13),
    (13, 15),
    (12, 14),
    (14, 16),
]

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]


print("=" * 65)
print("CUEIN - MEDIAPIPE MODEL TEST")
print("=" * 65)

print(f"\nMediaPipe version: {mp.__version__}")
print(f"OpenCV version: {cv2.__version__}")


# Verify model files
for model_path in [HAND_MODEL, POSE_MODEL]:

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found: {model_path}"
        )

    print(f"Model found: {model_path.name}")


# Load approved videos
reviews = pd.read_csv(
    REVIEW_PATH,
    dtype={"video_id": str}
)

validation = pd.read_csv(
    VALIDATION_PATH,
    dtype={"video_id": str}
)

approved_ids = set(
    reviews.loc[
        reviews["review_status"] == "approved",
        "video_id"
    ]
)

approved = validation[
    validation["video_id"].isin(approved_ids)
    & validation["status"].isin(
        ["passed", "review_required"]
    )
]

if approved.empty:
    raise ValueError("No approved videos found")


# Select the first approved video
sample = approved.iloc[0]

video_path = PROJECT_ROOT / sample["file_path"]

print(f"\nSelected sign: {sample['gloss'].upper()}")
print(f"Video ID: {sample['video_id']}")


# Read a frame from the middle of the signing segment
start = int(sample["segment_start_frame"])
end = int(sample["segment_end_exclusive"])

middle_frame = (start + end - 1) // 2

capture = cv2.VideoCapture(str(video_path))

try:

    capture.set(
        cv2.CAP_PROP_POS_FRAMES,
        middle_frame
    )

    success, frame = capture.read()

finally:

    capture.release()

if not success or frame is None:
    raise ValueError("Could not read sample frame")


# Convert OpenCV BGR image to RGB
rgb_frame = cv2.cvtColor(
    frame,
    cv2.COLOR_BGR2RGB
)

mp_image = mp.Image(
    image_format=mp.ImageFormat.SRGB,
    data=rgb_frame
)


# Configure the hand detection model
hand_options = vision.HandLandmarkerOptions(
    base_options=python.BaseOptions(
        model_asset_path=str(HAND_MODEL)
    ),
    running_mode=vision.RunningMode.IMAGE,
    num_hands=2,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
)


# Configure the pose detection model
pose_options = vision.PoseLandmarkerOptions(
    base_options=python.BaseOptions(
        model_asset_path=str(POSE_MODEL)
    ),
    running_mode=vision.RunningMode.IMAGE,
    num_poses=1,
    min_pose_detection_confidence=0.5,
    min_pose_presence_confidence=0.5,
    output_segmentation_masks=False,
)


# Initialize both models and detect landmarks
print("\nInitializing MediaPipe models...")

with (
    vision.HandLandmarker.create_from_options(
        hand_options
    ) as hand_detector,

    vision.PoseLandmarker.create_from_options(
        pose_options
    ) as pose_detector
):

    print("Both MediaPipe models initialized!")

    hand_results = hand_detector.detect(mp_image)

    pose_results = pose_detector.detect(mp_image)


# Display detection results
hand_count = len(hand_results.hand_landmarks)

pose_count = len(pose_results.pose_landmarks)

print(f"\nHands detected: {hand_count}")
print(f"Poses detected: {pose_count}")


# Create a visualization
output = frame.copy()

height, width = output.shape[:2]


def pixel_position(landmark):

    return (
        int(landmark.x * width),
        int(landmark.y * height)
    )


# Draw hand landmarks
for index, landmarks in enumerate(
    hand_results.hand_landmarks
):

    print(
        f"\nHand {index + 1}: "
        f"{len(landmarks)} landmarks"
    )

    if index < len(hand_results.handedness):

        category = hand_results.handedness[index][0]

        print(f"Handedness: {category.category_name}")
        print(f"Confidence: {category.score:.4f}")

    print(
        f"Example wrist coordinates: "
        f"x={landmarks[0].x:.4f}, "
        f"y={landmarks[0].y:.4f}, "
        f"z={landmarks[0].z:.4f}"
    )

    for first, second in HAND_CONNECTIONS:

        cv2.line(
            output,
            pixel_position(landmarks[first]),
            pixel_position(landmarks[second]),
            (136, 255, 0),
            3
        )

    for landmark in landmarks:

        cv2.circle(
            output,
            pixel_position(landmark),
            4,
            (68, 68, 255),
            -1
        )


# Draw selected upper-body landmarks
for landmarks in pose_results.pose_landmarks:

    print(
        f"\nTotal pose landmarks: {len(landmarks)}"
    )

    def visible(index):

        point = landmarks[index]

        return (
            (point.visibility or 0) >= 0.6
            and 0.02 <= point.x <= 0.98
            and 0.02 <= point.y <= 0.98
        )

    for first, second in UPPER_BODY_CONNECTIONS:

        if visible(first) and visible(second):

            cv2.line(
                output,
                pixel_position(landmarks[first]),
                pixel_position(landmarks[second]),
                (248, 189, 56),
                4
            )

    visible_points = 0

    for index in UPPER_BODY_POINTS:

        point = landmarks[index]

        print(
            f"Pose point {index}: "
            f"x={point.x:.4f}, "
            f"y={point.y:.4f}, "
            f"z={point.z:.4f}, "
            f"visibility={point.visibility or 0:.4f}"
        )

        if visible(index):

            visible_points += 1

            cv2.circle(
                output,
                pixel_position(point),
                6,
                (21, 204, 250),
                -1
            )

    print(
        f"\nVisible upper-body points: "
        f"{visible_points}/6"
    )


# Resize visualization for comfortable viewing
scale = min(
    960 / width,
    650 / height,
    1.0
)

display = cv2.resize(
    output,
    (
        max(1, int(width * scale)),
        max(1, int(height * scale))
    )
)

print("\n" + "=" * 65)
print("MEDIAPIPE TEST COMPLETED")
print("=" * 65)

print("\nPress any key in the preview window to close it.")

try:

    cv2.imshow(
        "CueIn - MediaPipe Landmark Test",
        display
    )

    cv2.waitKey(0)

finally:

    cv2.destroyAllWindows()
