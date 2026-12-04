
import sys
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(PROJECT_ROOT))

from ml.inference.preprocessor import CueInPreprocessor
from ml.inference.predictor import CueInPredictor


LANDMARK_DIR = PROJECT_ROOT / "data" / "landmarks"

TEMPORAL_DIR = PROJECT_ROOT / "data" / "temporal"

EVALUATION_DIR = (
    PROJECT_ROOT / "ml" / "evaluation"
    / "preprocessing"
)

EVALUATION_DIR.mkdir(
    parents=True, exist_ok=True
)

preprocessor = CueInPreprocessor()
predictor = CueInPredictor()

results = []

TOLERANCE = 0.00001

print("\n" + "=" * 65)
print("CUEIN - LIVE PREPROCESSING COMPATIBILITY TEST")
print("=" * 65)

reference_files = sorted(
    TEMPORAL_DIR.glob("*/*.npz")
)

if not reference_files:
    raise FileNotFoundError(
        "No temporal reference sequences found."
    )

print(f"\nReference sequences: {len(reference_files)}")


# ====================================================
# COMPARE NEW PIPELINE WITH ORIGINAL PIPELINE
# ====================================================

for reference_path in reference_files:

    sign_folder = reference_path.parent.name
    video_id = reference_path.stem

    raw_path = (
        LANDMARK_DIR
        / sign_folder
        / reference_path.name
    )

    sign = sign_folder.replace("_", " ")

    print(f"\n{sign.upper()} | Video {video_id}")

    try:

        with np.load(
            raw_path, allow_pickle=False
        ) as raw:

            features = raw["features"].copy()

            timestamps = raw["timestamps_ms"].copy()

            width = int(raw["width"])
            height = int(raw["height"])

        with np.load(
            reference_path,
            allow_pickle=False
        ) as reference:

            expected = reference["features"].copy()

        actual, metadata = preprocessor.preprocess(
            features,
            timestamps,
            width,
            height
        )

        shape_match = actual.shape == expected.shape

        if not shape_match:
            raise ValueError("Output shape mismatch.")

        difference = np.abs(actual - expected)

        max_error = float(difference.max())

        mean_error = float(difference.mean())

        coordinates_match = np.allclose(
            actual[:, :96],
            expected[:, :96],
            atol=TOLERANCE,
            rtol=0
        )

        masks_match = np.array_equal(
            actual[:, 96:106],
            expected[:, 96:106]
        )

        finite_values = bool(
            np.isfinite(actual).all()
        )

        expected_prediction = predictor.predict(
            expected
        )

        actual_prediction = predictor.predict(
            actual
        )

        prediction_match = (
            expected_prediction["status"]
            == actual_prediction["status"]
            and
            expected_prediction["predicted_sign"]
            == actual_prediction["predicted_sign"]
        )

        distance_match = np.isclose(
            expected_prediction["distance"],
            actual_prediction["distance"],
            atol=0.0001,
            rtol=0
        ) if (
            expected_prediction["distance"] is not None
            and actual_prediction["distance"] is not None
        ) else (
            expected_prediction["distance"]
            == actual_prediction["distance"]
        )

        passed = (
            shape_match
            and coordinates_match
            and masks_match
            and finite_values
            and prediction_match
            and distance_match
        )

        result = {
            "gloss": sign,
            "video_id": video_id,
            "original_frames": len(features),
            "trimmed_frames": metadata["trimmed_frames"],
            "output_frames": actual.shape[0],
            "features_per_frame": actual.shape[1],
            "shape_match": shape_match,
            "coordinates_match": coordinates_match,
            "masks_match": masks_match,
            "finite_values": finite_values,
            "maximum_absolute_error": max_error,
            "mean_absolute_error": mean_error,
            "prediction_match": prediction_match,
            "distance_match": distance_match,
            "predicted_sign": actual_prediction[
                "predicted_sign"
            ],
            "status": "passed" if passed else "failed",
            "error": ""
        }

        print(f"Original frames: {len(features)}")

        print(
            f"Trimmed frames: "
            f"{metadata['trimmed_frames']}"
        )

        print(f"Output shape: {actual.shape}")

        print(f"Maximum error: {max_error:.10f}")

        print(f"Masks match: {masks_match}")

        print(f"Prediction match: {prediction_match}")

        print(
            f"Status: {result['status'].upper()}"
        )

    except Exception as error:

        result = {
            "gloss": sign,
            "video_id": video_id,
            "status": "failed",
            "error": str(error)
        }

        print(f"FAILED: {error}")

    results.append(result)


# ====================================================
# SAVE COMPATIBILITY REPORT
# ====================================================

summary = pd.DataFrame(results)

report_path = (
    EVALUATION_DIR
    / "live_preprocessing_compatibility.csv"
)

summary.to_csv(report_path, index=False)

passed = int(
    (summary["status"] == "passed").sum()
)

failed = len(summary) - passed


# ====================================================
# TEST INVALID LIVE INPUT
# ====================================================

invalid_tests_passed = 0

empty_hands = np.zeros(
    (30, 158), dtype=np.float32
)

test_timestamps = np.arange(30) * 33

try:

    preprocessor.preprocess(
        empty_hands,
        test_timestamps,
        1280,
        720
    )

except ValueError:

    invalid_tests_passed += 1


try:

    preprocessor.preprocess(
        np.zeros((30, 100), dtype=np.float32),
        test_timestamps,
        1280,
        720
    )

except ValueError:

    invalid_tests_passed += 1


try:

    preprocessor.preprocess(
        empty_hands,
        np.zeros(30),
        1280,
        720
    )

except ValueError:

    invalid_tests_passed += 1


# ====================================================
# FINAL SUMMARY
# ====================================================

print("\n" + "=" * 65)
print("LIVE PREPROCESSING TEST SUMMARY")
print("=" * 65)

print(f"\nReference sequences: {len(summary)}")

print(f"Compatibility tests passed: {passed}")

print(f"Compatibility tests failed: {failed}")

print(
    f"Invalid input tests passed: "
    f"{invalid_tests_passed}/3"
)

if "maximum_absolute_error" in summary.columns:

    print(
        f"Maximum numerical error: "
        f"{summary['maximum_absolute_error'].max():.10f}"
    )

if "prediction_match" in summary.columns:

    print(
        f"Matching model predictions: "
        f"{int(summary['prediction_match'].eq(True).sum())}"
        f"/{len(summary)}"
    )

print(f"\nReport saved to: {report_path}")

if failed == 0 and invalid_tests_passed == 3:

    print("\nTraining pipeline compatibility: VERIFIED")

    print("Live preprocessing engine: READY")

    print("Frontend connected: NO")

    print("\nALL LIVE PREPROCESSING TESTS PASSED")

else:

    print("\nSequences requiring attention:")

    print(
        summary[
            summary["status"] == "failed"
        ].to_string(index=False)
    )

    raise SystemExit(
        "\nPreprocessing verification failed."
    )
