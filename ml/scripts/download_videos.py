
import json
import time
from pathlib import Path
from urllib.parse import urlparse

import cv2
import pandas as pd
import requests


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

VIDEO_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MAX_FILE_SIZE = 100 * 1024 * 1024

# Load filtered metadata
with open(METADATA_PATH, "r", encoding="utf-8") as file:
    records = json.load(file)


# Validate that OpenCV can decode a video
def validate_video(video_path):

    if not video_path.exists():
        return False, 0, 0

    capture = cv2.VideoCapture(str(video_path))

    try:
        if not capture.isOpened():
            return False, 0, 0

        fps = capture.get(cv2.CAP_PROP_FPS)
        frame_count = int(
            capture.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        success, frame = capture.read()

        valid = (
            success
            and frame is not None
            and fps > 0
            and frame_count > 0
        )

        return valid, fps, frame_count

    finally:
        capture.release()


# Download a directly accessible video
def download_video(session, url, destination):

    temporary_path = destination.with_suffix(".part.mp4")

    try:
        with session.get(
            url,
            stream=True,
            timeout=(10, 30)
        ) as response:

            response.raise_for_status()

            content_type = response.headers.get(
                "Content-Type", ""
            ).lower()

            if (
                "text/html" in content_type
                or "application/json" in content_type
            ):
                raise ValueError(
                    "URL returned a webpage instead of a video"
                )

            downloaded_bytes = 0

            with open(temporary_path, "wb") as file:

                for chunk in response.iter_content(
                    chunk_size=8192
                ):
                    if chunk:
                        downloaded_bytes += len(chunk)

                        if downloaded_bytes > MAX_FILE_SIZE:
                            raise ValueError(
                                "File exceeds maximum size"
                            )

                        file.write(chunk)

        valid, fps, frame_count = validate_video(
            temporary_path
        )

        if not valid:
            raise ValueError(
                "Downloaded file could not be decoded"
            )

        temporary_path.replace(destination)

        return fps, frame_count

    finally:
        temporary_path.unlink(missing_ok=True)


print("=" * 65)
print("CUEIN - WLASL VIDEO ACQUISITION")
print("=" * 65)

print(f"\nTotal target video instances: {len(records)}")

results = []

session = requests.Session()

session.headers.update({
    "User-Agent": "CueIn-Academic-Research/1.0"
})


# Process each annotated video instance
for index, record in enumerate(records, start=1):

    gloss = record["gloss"]
    video_id = str(record["video_id"])
    url = record.get("url") or ""

    folder_name = gloss.replace(" ", "_")

    sign_folder = VIDEO_DIR / folder_name

    sign_folder.mkdir(
        parents=True,
        exist_ok=True
    )

    destination = sign_folder / f"{video_id}.mp4"

    result = {
        "gloss": gloss,
        "video_id": video_id,
        "signer_id": record.get("signer_id"),
        "source": record.get("source"),
        "url": url,
        "status": "",
        "reason": "",
        "file_path": "",
        "fps": None,
        "frame_count": None,
    }

    print(
        f"\n[{index}/{len(records)}] "
        f"{gloss.upper()} | Video {video_id}"
    )

    # Check for an existing valid video
    valid, fps, frame_count = validate_video(
        destination
    )

    if valid:

        result["status"] = "already_available"
        result["file_path"] = str(
            destination.relative_to(PROJECT_ROOT)
        )
        result["fps"] = fps
        result["frame_count"] = frame_count

        print("Already available")

    else:

        hostname = (
            urlparse(url).hostname or ""
        ).lower()

        # Handle YouTube separately
        if (
            hostname == "youtu.be"
            or hostname.endswith(".youtu.be")
            or hostname == "youtube.com"
            or hostname.endswith(".youtube.com")
        ):

            result["status"] = "request_required"

            result["reason"] = (
                "YouTube source - request preprocessed video"
            )

            print(result["reason"])

        # Handle legacy ASLPro videos separately
        elif (
            record.get("source") == "aslpro"
            or urlparse(url).path.lower().endswith(".swf")
        ):

            result["status"] = "request_required"

            result["reason"] = (
                "Legacy video format - request preprocessed video"
            )

            print(result["reason"])

        elif urlparse(url).scheme not in ("http", "https"):

            result["status"] = "failed"
            result["reason"] = "Missing or unsupported URL"

            print(result["reason"])

        else:

            try:

                fps, frame_count = download_video(
                    session,
                    url,
                    destination
                )

                result["status"] = "downloaded"

                result["file_path"] = str(
                    destination.relative_to(PROJECT_ROOT)
                )

                result["fps"] = fps
                result["frame_count"] = frame_count

                print(
                    f"Downloaded successfully | "
                    f"FPS: {fps:.2f} | "
                    f"Frames: {frame_count}"
                )

            except Exception as error:

                result["status"] = "failed"
                result["reason"] = str(error)

                print(f"Unavailable: {error}")

            # Avoid sending requests too quickly
            time.sleep(1.5)

    results.append(result)


session.close()

# Create acquisition report
report = pd.DataFrame(results)

report_path = OUTPUT_DIR / "video_download_report.csv"

report.to_csv(report_path, index=False)

available_statuses = [
    "downloaded",
    "already_available",
]

available = report[
    report["status"].isin(available_statuses)
]

missing = report[
    ~report["status"].isin(available_statuses)
]

# Save missing video IDs
missing_path = OUTPUT_DIR / "missing.txt"

with open(missing_path, "w", encoding="utf-8") as file:

    for video_id in missing["video_id"]:
        file.write(f"{video_id}\n")


# Print final results
print("\n" + "=" * 65)
print("VIDEO ACQUISITION SUMMARY")
print("=" * 65)

print(f"\nTotal annotated instances: {len(report)}")
print(f"Available video files: {len(available)}")
print(f"Missing video files: {len(missing)}")

print("\nDOWNLOAD STATUS")
print(report["status"].value_counts().to_string())

print("\nAVAILABLE VIDEOS PER SIGN")

sign_counts = (
    available.groupby("gloss")
    .size()
    .reindex(
        ["hello", "thank you", "please", "yes", "no"],
        fill_value=0
    )
)

print(sign_counts.to_string())

print("\nMISSING VIDEOS PER SIGN")

missing_counts = (
    missing.groupby("gloss")
    .size()
    .reindex(
        ["hello", "thank you", "please", "yes", "no"],
        fill_value=0
    )
)

print(missing_counts.to_string())

print(f"\nDownload report: {report_path}")
print(f"Missing video IDs: {missing_path}")

print(
    "\nNote: Available files still require "
    "full video and annotation validation."
)

print("\nVIDEO ACQUISITION COMPLETED")
