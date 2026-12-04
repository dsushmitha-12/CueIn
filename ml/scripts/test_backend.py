
import sys
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient


PROJECT_ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(PROJECT_ROOT))

from backend.main import app


LANDMARK_DIR = (
    PROJECT_ROOT / "data" / "landmarks"
)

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


def load_sample(sign):

    folder = LANDMARK_DIR / sign.replace(" ", "_")

    files = sorted(folder.glob("*.npz"))

    if not files:

        raise FileNotFoundError(
            f"No samples found for {sign}"
        )

    with np.load(
        files[0],
        allow_pickle=False
    ) as data:

        return {
            "schema_version": "1.0",
            "target_sign": sign,
            "features": data["features"].tolist(),
            "timestamps_ms": (
                data["timestamps_ms"].tolist()
            ),
            "width": int(data["width"]),
            "height": int(data["height"])
        }


print("=" * 65)
print("CUEIN - BACKEND API TEST")
print("=" * 65)


with TestClient(app) as client:

    # TEST 1: Root endpoint
    response = client.get("/")

    run_test(
        "Root endpoint",
        response.status_code == 200
        and response.json()["status"] == "running"
    )

    # TEST 2: Health endpoint
    response = client.get("/health")

    run_test(
        "Backend health check",
        response.status_code == 200
        and response.json()["model_loaded"] is True
        and response.json()["preprocessor_ready"] is True
    )

    # TEST 3: Supported signs
    response = client.get("/api/signs")

    run_test(
        "Five supported signs",
        response.status_code == 200
        and response.json()["total"] == 5
    )

    # TESTS 4-8: Recognize stored examples
    for sign in [
        "hello",
        "thank you",
        "please",
        "yes",
        "no"
    ]:

        payload = load_sample(sign)

        response = client.post(
            "/api/predict",
            json=payload
        )

        result = response.json()

        print(f"\nTarget: {sign}")
        print(f"Response: {result}")

        run_test(
            f"End-to-end {sign.upper()} recognition",
            response.status_code == 200
            and result.get("status") == "recognized"
            and result.get("predicted_sign") == sign
            and result.get("target_match") is True
        )

    # TEST 9: Incorrect target
    payload = load_sample("hello")

    payload["target_sign"] = "please"

    response = client.post(
        "/api/predict",
        json=payload
    )

    result = response.json()

    run_test(
        "Target mismatch",
        response.status_code == 200
        and result.get("predicted_sign") == "hello"
        and result.get("target_match") is False
    )

    # TEST 10: Missing hands
    payload = load_sample("hello")

    features = np.asarray(
        payload["features"],
        dtype=np.float32
    )

    features[:, :126] = 0
    features[:, 150:152] = 0

    payload["features"] = features.tolist()

    response = client.post(
        "/api/predict",
        json=payload
    )

    run_test(
        "Missing hands handled",
        response.status_code == 200
        and response.json().get("status")
        == "insufficient_landmarks"
    )

    # TEST 11: Missing shoulders
    payload = load_sample("hello")

    features = np.asarray(
        payload["features"],
        dtype=np.float32
    )

    features[:, 126:132] = 0
    features[:, 152:154] = 0

    payload["features"] = features.tolist()

    response = client.post(
        "/api/predict",
        json=payload
    )

    run_test(
        "Missing shoulders handled",
        response.status_code == 200
        and response.json().get("status")
        == "insufficient_landmarks"
    )

    # TEST 12: Invalid feature dimensions
    payload = load_sample("hello")

    payload["features"][0] = [0] * 100

    response = client.post(
        "/api/predict",
        json=payload
    )

    run_test(
        "Invalid dimensions rejected",
        response.status_code == 422
    )

    # TEST 13: Invalid target sign
    payload = load_sample("hello")

    payload["target_sign"] = "unsupported"

    response = client.post(
        "/api/predict",
        json=payload
    )

    run_test(
        "Unsupported sign rejected",
        response.status_code == 422
    )

    # TEST 14: Invalid timestamp count
    payload = load_sample("hello")

    payload["timestamps_ms"] = (
        payload["timestamps_ms"][:-1]
    )

    response = client.post(
        "/api/predict",
        json=payload
    )

    run_test(
        "Invalid timestamp count rejected",
        response.status_code == 422
    )

    # TEST 15: Invalid timestamp order
    payload = load_sample("hello")

    payload["timestamps_ms"][1] = (
        payload["timestamps_ms"][0]
    )

    response = client.post(
        "/api/predict",
        json=payload
    )

    run_test(
        "Invalid timestamp order rejected",
        response.status_code == 422
    )

    # TEST 16: Distant synthetic gesture
    payload = load_sample("hello")

    features = np.asarray(
        payload["features"],
        dtype=np.float32
    )

    for hand_index in range(2):

        valid = (
            features[:, 150 + hand_index] == 1
        )

        start = hand_index * 63
        end = start + 63

        features[valid, start:end] += 5.0

    payload["features"] = features.tolist()

    response = client.post(
        "/api/predict",
        json=payload
    )

    run_test(
        "Uncertain synthetic gesture rejected",
        response.status_code == 200
        and response.json().get("status")
        == "uncertain"
    )

    # TEST 17: Frontend CORS permission
    response = client.options(
        "/api/predict",
        headers={
            "Origin": "http://localhost:5173",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": (
                "content-type"
            )
        }
    )

    run_test(
        "Frontend CORS permission",
        response.status_code == 200
        and response.headers.get(
            "access-control-allow-origin"
        ) == "http://localhost:5173"
    )


print("\n" + "=" * 65)
print("BACKEND API TEST SUMMARY")
print("=" * 65)

print(f"\nTotal tests: {total}")
print(f"Passed tests: {passed}")
print(f"Failed tests: {total - passed}")

if passed == total:

    print("\nAPI endpoints: VERIFIED")
    print("Raw landmark preprocessing: CONNECTED")
    print("Trained KNN model: CONNECTED")
    print("Uncertainty rejection: CONNECTED")
    print("Frontend CORS configuration: VERIFIED")
    print("Frontend connected: NO")

    print("\nALL BACKEND API TESTS PASSED")

else:

    raise SystemExit(
        "\nSome backend tests failed."
    )
