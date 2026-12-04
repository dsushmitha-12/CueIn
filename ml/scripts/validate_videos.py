
import json
import math
from pathlib import Path

import cv2
import pandas as pd


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]

METADATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "cuein_wlasl_metadata.json"
)

VIDEO_DIR = PROJECT_ROOT / "data" / "raw" / "videos"

OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

ANNOTATION_FPS = 25


# Load WLASL metadata
with open(METADATA_PATH, "r", encoding="utf-8") as file:
    records = json.load(file)


print("=" * 65)
print("CUEIN - VIDEO VALIDATION")
print("=" * 65)

results = []


# Examine each downloaded video
for record in records:

    gloss = record["gloss"]
    video_id = str(record["video_id"])

    video_path = (
        VIDEO_DIR
        / gloss.replace(" ", "_")
        / f"{video_id}.mp4"
    )

    # Skip videos that have not been downloaded
    if not video_path.exists():
        continue

    print(f"\nValidating: {gloss.upper()} | {video_id}")

    result = {
        "gloss": gloss,
        "video_id": video_id,
        "signer_id": record.get("signer_id"),
        "original_split": record.get("split"),
        "source": record.get("source"),
        "file_path": str(
            video_path.relative_to(PROJECT_ROOT)
        ),
        "width": None,
        "height": None,
        "fps": None,
        "reported_frame_count": None,
        "readable_frames": 0,
        "duration_seconds": None,
        "annotation_start": record.get("frame_start"),
        "annotation_end": record.get("frame_end"),
        "segment_start_frame": None,
        "segment_end_exclusive": None,
        "segment_frame_count": None,
        "segment_duration_seconds": None,
        "status": "",
        "reason": "",
        "quality_warning": "",
    }

    capture = cv2.VideoCapture(str(video_path))

    try:

        if not capture.isOpened():
            raise ValueError("Video could not be opened")

        width = int(
            capture.get(cv2.CAP_PROP_FRAME_WIDTH)
        )

        height = int(
            capture.get(cv2.CAP_PROP_FRAME_HEIGHT)
        )

        fps = capture.get(cv2.CAP_PROP_FPS)

        reported_frames = int(
            capture.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        result["width"] = width
        result["height"] = height
        result["fps"] = fps
        result["reported_frame_count"] = reported_frames

        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("Invalid frame rate")

        if width <= 0 or height <= 0:
            raise ValueError("Invalid video dimensions")

        # Decode every frame
        readable_frames = 0

        while True:

            success, frame = capture.read()

            if not success:
                break

            if frame is None or frame.size == 0:
                break

            readable_frames += 1

        result["readable_frames"] = readable_frames

        if readable_frames == 0:
            raise ValueError("No readable frames")

        duration = readable_frames / fps

        result["duration_seconds"] = round(
            duration, 3
        )

        warnings = []

        # Identify potential quality issues
        if (
            reported_frames > 0
            and readable_frames < reported_frames
        ):
            warnings.append(
                "Fewer readable frames than reported"
            )

        if width < 200 or height < 200:
            warnings.append("Low video resolution")

        if fps < 15:
            warnings.append("Low frame rate")

        # Original WLASL annotations are 1-indexed
        annotation_start = int(
            record["frame_start"]
        )

        annotation_end = int(
            record["frame_end"]
        )

        if annotation_start < 1:
            raise ValueError("Invalid start annotation")

        if (
            annotation_end != -1
            and annotation_end < annotation_start
        ):
            raise ValueError("Invalid end annotation")

        # Convert annotation start to seconds
        start_seconds = (
            annotation_start - 1
        ) / ANNOTATION_FPS

        # Convert to the actual video's frame rate
        segment_start = math.floor(
            start_seconds * fps
        )

        if annotation_end == -1:

            segment_end = readable_frames

        else:

            end_seconds = (
                annotation_end / ANNOTATION_FPS
            )

            expected_end = math.ceil(
                end_seconds * fps
            )

            if expected_end > readable_frames:
                warnings.append(
                    "Annotation end exceeds video length"
                )

            segment_end = min(
                expected_end,
                readable_frames
            )

        if segment_start >= readable_frames:
            raise ValueError(
                "Annotation start exceeds video length"
            )

        if segment_end <= segment_start:
            raise ValueError(
                "Invalid signing segment"
            )

        segment_frames = (
            segment_end - segment_start
        )

        segment_duration = segment_frames / fps

        result["segment_start_frame"] = segment_start

        result["segment_end_exclusive"] = segment_end

        result["segment_frame_count"] = segment_frames

        result["segment_duration_seconds"] = round(
            segment_duration, 3
        )

        if segment_frames < 5:
            warnings.append(
                "Very few frames in signing segment"
            )

        if segment_duration < 0.3:
            warnings.append(
                "Very short signing segment"
            )

        if segment_duration > 10:
            warnings.append(
                "Unusually long signing segment"
            )

        result["quality_warning"] = "; ".join(warnings)

        if warnings:
            result["status"] = "review_required"
        else:
            result["status"] = "passed"

        print(f"Resolution: {width} x {height}")
        print(f"FPS: {fps:.2f}")
        print(f"Readable frames: {readable_frames}")
        print(f"Duration: {duration:.2f} seconds")

        print(
            f"Signing segment: "
            f"{segment_start} to {segment_end - 1}"
        )

        print(
            f"Signing duration: "
            f"{segment_duration:.2f} seconds"
        )

        print(f"Status: {result['status']}")

        if warnings:
            print(
                f"Warnings: "
                f"{result['quality_warning']}"
            )

    except Exception as error:

        result["status"] = "failed"
        result["reason"] = str(error)

        print(f"Validation failed: {error}")

    finally:

        capture.release()

    results.append(result)


# Create validation report
report = pd.DataFrame(results)

if report.empty:
    raise ValueError("No downloaded videos were found")

report_path = (
    OUTPUT_DIR / "video_validation_report.csv"
)

report.to_csv(report_path, index=False)


# Display summary
print("\n" + "=" * 65)
print("VIDEO VALIDATION SUMMARY")
print("=" * 65)

print(f"\nTotal videos examined: {len(report)}")

print("\nVALIDATION STATUS")
print(report["status"].value_counts().to_string())

print("\nVALIDATION STATUS PER SIGN")

status_table = pd.crosstab(
    report["gloss"],
    report["status"]
)

print(status_table.to_string())

print("\nVIDEO FRAME RATE DISTRIBUTION")

print(
    report["fps"]
    .round(2)
    .value_counts()
    .sort_index()
    .to_string()
)

print("\nUNIQUE SIGNERS PER SIGN")

print(
    report.groupby("gloss")["signer_id"]
    .nunique()
    .to_string()
)

print("\nSIGNING DURATION STATISTICS")

print(
    report["segment_duration_seconds"]
    .describe()
    .round(3)
    .to_string()
)

# Display videos requiring attention
attention = report[
    report["status"] != "passed"
]

if not attention.empty:

    print("\nVIDEOS REQUIRING ATTENTION")

    print(
        attention[
            [
                "gloss",
                "video_id",
                "status",
                "reason",
                "quality_warning",
            ]
        ].to_string(index=False)
    )

print(f"\nValidation report: {report_path}")

print(
    "\nNote: Passing automated validation does not "
    "confirm that the sign or annotation is correct."
)

print(
    "Visual inspection is required before training."
)

print("\nVIDEO VALIDATION COMPLETED")
