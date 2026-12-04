
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]

OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"

VALIDATION_PATH = (
    OUTPUT_DIR / "video_validation_report.csv"
)

REVIEW_PATH = (
    OUTPUT_DIR / "video_manual_review.csv"
)

WINDOW_NAME = "CueIn - Dataset Reviewer"

DISPLAY_WIDTH = 960
VIDEO_HEIGHT = 540
PANEL_HEIGHT = 160


# Load automated validation results
videos = pd.read_csv(
    VALIDATION_PATH,
    dtype={"video_id": str}
)

videos = videos[
    videos["status"].isin(
        ["passed", "review_required"]
    )
].reset_index(drop=True)


# Resume previously saved reviews
if REVIEW_PATH.exists():

    previous_reviews = pd.read_csv(
        REVIEW_PATH,
        dtype={"video_id": str}
    )

    reviews = previous_reviews.to_dict(
        orient="records"
    )

else:

    reviews = []


reviewed_ids = {
    str(review["video_id"])
    for review in reviews
}


# Save progress after each review
def save_reviews():

    pd.DataFrame(reviews).to_csv(
        REVIEW_PATH,
        index=False
    )


# Draw text on the information panel
def draw_text(
    image,
    text,
    position,
    color=(255, 255, 255),
    scale=0.65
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


# Resize video without distorting its proportions
def resize_frame(frame):

    height, width = frame.shape[:2]

    scale = min(
        DISPLAY_WIDTH / width,
        VIDEO_HEIGHT / height
    )

    new_width = max(1, int(width * scale))
    new_height = max(1, int(height * scale))

    resized = cv2.resize(
        frame,
        (new_width, new_height)
    )

    canvas = np.zeros(
        (VIDEO_HEIGHT, DISPLAY_WIDTH, 3),
        dtype=np.uint8
    )

    x = (DISPLAY_WIDTH - new_width) // 2
    y = (VIDEO_HEIGHT - new_height) // 2

    canvas[
        y:y + new_height,
        x:x + new_width
    ] = resized

    return canvas


# Review an individual video
def review_video(row, index, total):

    video_path = (
        PROJECT_ROOT / row["file_path"]
    )

    capture = cv2.VideoCapture(
        str(video_path)
    )

    if not capture.isOpened():

        capture.release()

        print("Could not open video.")

        return "unsure"

    fps = float(row["fps"])

    start_frame = int(
        row["segment_start_frame"]
    )

    end_frame = int(
        row["segment_end_exclusive"]
    )

    frame_delay = 1 / fps

    capture.set(
        cv2.CAP_PROP_POS_FRAMES,
        start_frame
    )

    frame_index = start_frame
    paused = False
    current_frame = None

    try:

        while True:

            started = time.perf_counter()

            if not paused or current_frame is None:

                if frame_index >= end_frame:

                    capture.set(
                        cv2.CAP_PROP_POS_FRAMES,
                        start_frame
                    )

                    frame_index = start_frame

                success, frame = capture.read()

                if not success:

                    capture.set(
                        cv2.CAP_PROP_POS_FRAMES,
                        start_frame
                    )

                    frame_index = start_frame

                    success, frame = capture.read()

                    if not success:
                        return "unsure"

                current_frame = frame
                frame_index += 1

            video_canvas = resize_frame(
                current_frame
            )

            panel = np.full(
                (PANEL_HEIGHT, DISPLAY_WIDTH, 3),
                (35, 30, 25),
                dtype=np.uint8
            )

            draw_text(
                panel,
                f"CUEIN DATASET REVIEW | {index}/{total}",
                (20, 28),
                (255, 200, 100)
            )

            draw_text(
                panel,
                f"Expected sign: {row['gloss'].upper()}",
                (20, 58),
                scale=0.8
            )

            draw_text(
                panel,
                f"Video ID: {row['video_id']} | "
                f"Signer: {row['signer_id']} | "
                f"FPS: {fps:.2f}",
                (20, 87)
            )

            draw_text(
                panel,
                "A: Approve",
                (20, 117),
                (80, 230, 80)
            )

            draw_text(
                panel,
                "R: Reject",
                (220, 117),
                (80, 80, 255)
            )

            draw_text(
                panel,
                "U: Unsure",
                (420, 117),
                (0, 200, 255)
            )

            draw_text(
                panel,
                "SPACE: Pause | P: Replay | Q: Save and quit",
                (20, 145),
                (210, 210, 210),
                scale=0.55
            )

            if paused:

                draw_text(
                    video_canvas,
                    "PAUSED",
                    (20, 35),
                    (0, 255, 255)
                )

            display = np.vstack(
                [video_canvas, panel]
            )

            cv2.imshow(
                WINDOW_NAME,
                display
            )

            elapsed = (
                time.perf_counter() - started
            )

            delay = max(
                1,
                int(
                    (frame_delay - elapsed) * 1000
                )
            )

            key = cv2.waitKey(delay) & 0xFF

            if key == ord("a"):
                return "approved"

            if key == ord("r"):
                return "rejected"

            if key == ord("u"):
                return "unsure"

            if key == ord("q"):
                return "quit"

            if key == 32:
                paused = not paused

            if key == ord("p"):

                capture.set(
                    cv2.CAP_PROP_POS_FRAMES,
                    start_frame
                )

                frame_index = start_frame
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
print("CUEIN - MANUAL VIDEO REVIEW")
print("=" * 65)

print(f"\nTotal videos: {len(videos)}")
print(f"Previously reviewed: {len(reviewed_ids)}")

print("\nKEYBOARD CONTROLS")
print("A - Approve")
print("R - Reject")
print("U - Unsure")
print("SPACE - Pause or resume")
print("P - Replay")
print("Q - Save and quit")


# Review all available videos
try:

    for index, row in videos.iterrows():

        video_id = str(row["video_id"])

        if video_id in reviewed_ids:
            continue

        print(
            f"\n[{index + 1}/{len(videos)}] "
            f"{row['gloss'].upper()} | {video_id}"
        )

        decision = review_video(
            row,
            index + 1,
            len(videos)
        )

        if decision == "quit":

            print("\nReview paused.")
            break

        reviews.append({
            "gloss": row["gloss"],
            "video_id": video_id,
            "signer_id": row["signer_id"],
            "file_path": row["file_path"],
            "review_status": decision,
        })

        reviewed_ids.add(video_id)

        save_reviews()

        print(f"Decision: {decision}")

finally:

    cv2.destroyAllWindows()


# Display review summary
print("\n" + "=" * 65)
print("MANUAL REVIEW SUMMARY")
print("=" * 65)

print(f"\nTotal available videos: {len(videos)}")
print(f"Total reviewed: {len(reviewed_ids)}")

print(
    f"Remaining: "
    f"{len(set(videos['video_id']) - reviewed_ids)}"
)

if reviews:

    report = pd.DataFrame(reviews)

    print("\nREVIEW STATUS")

    print(
        report["review_status"]
        .value_counts()
        .to_string()
    )

    print("\nREVIEW STATUS PER SIGN")

    print(
        pd.crosstab(
            report["gloss"],
            report["review_status"]
        ).to_string()
    )

    print(f"\nReview report: {REVIEW_PATH}")

print("\nMANUAL REVIEW SESSION COMPLETED")
