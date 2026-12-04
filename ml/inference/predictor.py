
import json
from pathlib import Path

import joblib
import numpy as np


# =====================================================
# PROJECT PATHS
# =====================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_DIR = PROJECT_ROOT / "ml" / "models" / "knn"

UNCERTAINTY_DIR = (
    PROJECT_ROOT / "ml" / "evaluation" / "uncertainty"
)


# =====================================================
# CUEIN PREDICTION ENGINE
# =====================================================

class CueInPredictor:

    def __init__(self):

        model_path = (
            MODEL_DIR / "cuein_knn_model.joblib"
        )

        config_path = (
            MODEL_DIR / "model_config.json"
        )

        rejection_path = (
            UNCERTAINTY_DIR / "rejection_config.json"
        )

        # Verify required files
        for path in [
            model_path,
            config_path,
            rejection_path
        ]:

            if not path.exists():

                raise FileNotFoundError(
                    f"Required file missing: {path}"
                )

        # Load model configuration
        with open(
            config_path,
            "r",
            encoding="utf-8"
        ) as file:

            self.config = json.load(file)

        # Load uncertainty configuration
        with open(
            rejection_path,
            "r",
            encoding="utf-8"
        ) as file:

            self.rejection_config = json.load(file)

        # Load our locally trained KNN model
        self.model = joblib.load(model_path)

        self.target_frames = int(
            self.config["frames_per_sequence"]
        )

        self.feature_count = int(
            self.config["features_per_frame"]
        )

        self.class_names = (
            self.config["class_names"]
        )

        self.maximum_distance = float(
            self.rejection_config["maximum_distance"]
        )

        # Experimental input quality requirements
        self.minimum_hand_coverage = 0.70

        self.minimum_shoulder_coverage = 0.70

        # Verify model compatibility
        expected_features = (
            self.target_frames
            * self.feature_count
        )

        if self.model.n_features_in_ != expected_features:

            raise ValueError(
                "Model feature count mismatch."
            )

        if self.model.n_neighbors != 1:

            raise ValueError(
                "Expected a 1-nearest-neighbor model."
            )

        if self.model.metric != "euclidean":

            raise ValueError(
                "Unexpected distance metric."
            )

        if not np.array_equal(
            self.model.classes_,
            np.arange(len(self.class_names))
        ):

            raise ValueError(
                "Model class mapping mismatch."
            )

        if (
            not np.isfinite(self.maximum_distance)
            or self.maximum_distance <= 0
        ):

            raise ValueError(
                "Invalid rejection threshold."
            )

        print("CueIn prediction engine loaded.")

        print(
            f"Input shape: "
            f"({self.target_frames}, "
            f"{self.feature_count})"
        )

        print(
            f"Distance threshold: "
            f"{self.maximum_distance:.6f}"
        )


    # =================================================
    # INPUT VALIDATION
    # =================================================

    def validate_sequence(self, sequence):

        sequence = np.asarray(
            sequence,
            dtype=np.float32
        )

        expected_shape = (
            self.target_frames,
            self.feature_count
        )

        if sequence.shape != expected_shape:

            raise ValueError(
                f"Expected shape {expected_shape}, "
                f"received {sequence.shape}"
            )

        if not np.isfinite(sequence).all():

            raise ValueError(
                "Sequence contains invalid values."
            )

        if not np.isin(
            sequence[:, 96:106],
            [0, 1]
        ).all():

            raise ValueError(
                "Invalid landmark masks."
            )

        original_presence = (
            sequence[:, 96:98] == 1
        )

        interpolation_mask = (
            sequence[:, 98:100] == 1
        )

        effective_presence = (
            original_presence
            | interpolation_mask
        )

        pose_validity = (
            sequence[:, 100:106] == 1
        )

        hand_coverage = float(
            effective_presence.any(axis=1).mean()
        )

        shoulder_coverage = float(
            pose_validity[:, :2].all(axis=1).mean()
        )

        return (
            sequence,
            hand_coverage,
            shoulder_coverage
        )


    # =================================================
    # MODEL PREDICTION
    # =================================================

    def predict(self, sequence):

        (
            sequence,
            hand_coverage,
            shoulder_coverage
        ) = self.validate_sequence(sequence)

        result = {
            "status": None,
            "predicted_sign": None,
            "distance": None,
            "distance_threshold":
                self.maximum_distance,
            "hand_coverage":
                round(hand_coverage, 4),
            "shoulder_coverage":
                round(shoulder_coverage, 4),
            "message": None,
            "experimental": True
        }

        # Reject poor camera positioning
        if shoulder_coverage < (
            self.minimum_shoulder_coverage
        ):

            result["status"] = "insufficient_landmarks"

            result["message"] = (
                "Please position yourself so both "
                "shoulders are visible."
            )

            return result

        # Reject insufficient hand observations
        if hand_coverage < (
            self.minimum_hand_coverage
        ):

            result["status"] = "insufficient_landmarks"

            result["message"] = (
                "Please keep your signing hand "
                "visible throughout the movement."
            )

            return result

        # Flatten the sequence
        model_input = sequence.reshape(
            1,
            self.target_frames * self.feature_count
        )

        # Obtain nearest-neighbor distance
        distances, _ = self.model.kneighbors(
            model_input,
            n_neighbors=1,
            return_distance=True
        )

        distance = float(distances[0, 0])

        result["distance"] = round(distance, 6)

        # Reject uncertain predictions
        if distance > self.maximum_distance:

            result["status"] = "uncertain"

            result["message"] = (
                "The sign could not be recognized "
                "reliably. Please try again."
            )

            return result

        # Recognize the sign
        label = int(
            self.model.predict(model_input)[0]
        )

        predicted_sign = self.class_names[label]

        result["status"] = "recognized"

        result["predicted_sign"] = predicted_sign

        result["message"] = (
            f"Recognized sign: "
            f"{predicted_sign.title()}"
        )

        return result


    # =================================================
    # PRACTICE FEEDBACK
    # =================================================

    def evaluate_practice(
        self,
        sequence,
        target_sign
    ):

        target_sign = target_sign.strip().lower()

        if target_sign not in self.class_names:

            raise ValueError(
                f"Unsupported target sign: {target_sign}"
            )

        result = self.predict(sequence)

        result["target_sign"] = target_sign

        result["target_match"] = None

        if result["status"] != "recognized":

            return result

        target_match = (
            result["predicted_sign"] == target_sign
        )

        result["target_match"] = target_match

        if target_match:

            result["message"] = (
                f"Great! Your movement was recognized "
                f"as {target_sign.title()}."
            )

        else:

            result["message"] = (
                f"The model recognized "
                f"{result['predicted_sign'].title()} "
                f"instead of {target_sign.title()}. "
                f"Try again."
            )

        return result
