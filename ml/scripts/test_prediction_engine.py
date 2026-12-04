
import json
import sys
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(PROJECT_ROOT))

from ml.inference.predictor import CueInPredictor


TRAINING_DIR = (
    PROJECT_ROOT / "data" / "training"
)


print("=" * 65)
print("CUEIN - PREDICTION ENGINE TEST")
print("=" * 65)


# Load prediction engine
predictor = CueInPredictor()


# Load prepared sequences
with np.load(
    TRAINING_DIR / "cuein_dataset.npz",
    allow_pickle=False
) as data:

    X = data["X"].astype(np.float32)

    y = data["y"]

    class_names = data["class_names"].astype(str)


passed = 0

total = 0


def run_test(name, condition):

    global passed, total

    total += 1

    if condition:

        passed += 1

        print(f"PASS: {name}")

    else:

        print(f"FAIL: {name}")


# =====================================================
# TEST 1: RECOGNIZE ONE STORED SAMPLE PER CLASS
# =====================================================

print("\nTEST 1 - STORED SIGNING SEQUENCES")

for label, sign in enumerate(class_names):

    index = np.flatnonzero(y == label)[0]

    result = predictor.evaluate_practice(
        X[index],
        str(sign)
    )

    print(
        "\n" + json.dumps(
            result,
            indent=4
        )
    )

    run_test(
        f"Stored {sign.upper()} sample",
        result["status"] == "recognized"
        and result["target_match"] is True
    )


# =====================================================
# TEST 2: WRONG TARGET SIGN
# =====================================================

print("\nTEST 2 - WRONG TARGET SIGN")

hello_index = np.flatnonzero(y == 0)[0]

result = predictor.evaluate_practice(
    X[hello_index],
    "please"
)

print(json.dumps(result, indent=4))

run_test(
    "Detect target mismatch",
    result["status"] == "recognized"
    and result["predicted_sign"] == "hello"
    and result["target_match"] is False
)


# =====================================================
# TEST 3: NO HANDS VISIBLE
# =====================================================

print("\nTEST 3 - NO HANDS VISIBLE")

no_hands = X[hello_index].copy()

no_hands[:, :84] = 0

no_hands[:, 96:100] = 0

result = predictor.predict(no_hands)

print(json.dumps(result, indent=4))

run_test(
    "Reject missing hands",
    result["status"] == "insufficient_landmarks"
    and result["predicted_sign"] is None
)


# =====================================================
# TEST 4: NO SHOULDERS VISIBLE
# =====================================================

print("\nTEST 4 - NO SHOULDERS VISIBLE")

no_shoulders = X[hello_index].copy()

no_shoulders[:, 84:88] = 0

no_shoulders[:, 100:102] = 0

result = predictor.predict(no_shoulders)

print(json.dumps(result, indent=4))

run_test(
    "Reject missing shoulders",
    result["status"] == "insufficient_landmarks"
    and result["predicted_sign"] is None
)


# =====================================================
# TEST 5: DISTANT SYNTHETIC INPUT
# =====================================================

print("\nTEST 5 - UNCERTAIN INPUT")

uncertain_sequence = X[hello_index].copy()

# Artificially alter detected hand coordinates.
# This is a software test, not a real ASL gesture.

effective_presence = (
    (uncertain_sequence[:, 96:98] == 1)
    |
    (uncertain_sequence[:, 98:100] == 1)
)

for hand_index in range(2):

    start = hand_index * 42

    end = start + 42

    valid_frames = effective_presence[:, hand_index]

    uncertain_sequence[
        valid_frames,
        start:end
    ] += 5.0

result = predictor.predict(
    uncertain_sequence
)

print(json.dumps(result, indent=4))

run_test(
    "Reject distant synthetic input",
    result["status"] == "uncertain"
    and result["predicted_sign"] is None
)


# =====================================================
# TEST 6: INVALID INPUT SHAPE
# =====================================================

print("\nTEST 6 - INVALID INPUT SHAPE")

try:

    predictor.predict(
        np.zeros((10, 106), dtype=np.float32)
    )

    run_test(
        "Reject incorrect dimensions",
        False
    )

except ValueError:

    run_test(
        "Reject incorrect dimensions",
        True
    )


# =====================================================
# TEST 7: INVALID NUMERICAL VALUES
# =====================================================

print("\nTEST 7 - INVALID NUMERICAL VALUES")

invalid_sequence = X[hello_index].copy()

invalid_sequence[0, 0] = np.nan

try:

    predictor.predict(invalid_sequence)

    run_test(
        "Reject NaN values",
        False
    )

except ValueError:

    run_test(
        "Reject NaN values",
        True
    )


# =====================================================
# TEST 8: INVALID MASK VALUES
# =====================================================

print("\nTEST 8 - INVALID MASK VALUES")

invalid_mask = X[hello_index].copy()

invalid_mask[0, 96] = 0.5

try:

    predictor.predict(invalid_mask)

    run_test(
        "Reject invalid masks",
        False
    )

except ValueError:

    run_test(
        "Reject invalid masks",
        True
    )


# =====================================================
# TEST 9: UNSUPPORTED TARGET
# =====================================================

print("\nTEST 9 - UNSUPPORTED TARGET")

try:

    predictor.evaluate_practice(
        X[hello_index],
        "unsupported sign"
    )

    run_test(
        "Reject unsupported target",
        False
    )

except ValueError:

    run_test(
        "Reject unsupported target",
        True
    )


# =====================================================
# FINAL SUMMARY
# =====================================================

print("\n" + "=" * 65)
print("PREDICTION ENGINE TEST SUMMARY")
print("=" * 65)

print(f"\nTotal tests: {total}")

print(f"Passed tests: {passed}")

print(f"Failed tests: {total - passed}")

print(
    f"Model loaded: YES"
)

print(
    f"Uncertainty rejection: ENABLED"
)

print(
    f"Landmark quality checks: ENABLED"
)

print(
    f"Target sign comparison: ENABLED"
)

print(
    f"Raw webcam preprocessing: NOT CONNECTED"
)

print(
    f"Frontend connected: NO"
)

if passed == total:

    print(
        "\nALL PREDICTION ENGINE TESTS PASSED"
    )

else:

    raise SystemExit(
        "\nSome tests failed. Review the output."
    )
