
import json
from pathlib import Path

import numpy as np

from ml.inference.predictor import CueInPredictor

from ml.scripts.compare_motion_normalization import (
    dominant_hand,
    make_features,
    dtw_distance
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_DIR = (
    PROJECT_ROOT / "ml" / "models" / "hybrid"
)


class CueInHybridPredictor(CueInPredictor):

    def __init__(self):

        config_path = (
            MODEL_DIR / "hybrid_config.json"
        )

        reference_path = (
            MODEL_DIR / "hybrid_reference_data.npz"
        )

        for path in [config_path, reference_path]:

            if not path.exists():

                raise FileNotFoundError(
                    f"Required hybrid file missing: {path}"
                )

        with open(
            config_path,
            "r",
            encoding="utf-8"
        ) as file:

            self.config = json.load(file)

        with np.load(
            reference_path,
            allow_pickle=False
        ) as data:

            self.wrist_features = data[
                "wrist_features"
            ]

            self.dtw_sequences = data[
                "dtw_sequences"
            ]

            self.labels = data["labels"]

            reference_classes = [
                str(name)
                for name in data["class_names"]
            ]

        self.target_frames = 32
        self.feature_count = 106

        self.class_names = self.config[
            "class_names"
        ]

        self.wrist_weight = float(
            self.config["wrist_weight"]
        )

        self.dtw_weight = float(
            self.config["dtw_weight"]
        )

        self.dtw_window = int(
            self.config["dtw_window"]
        )

        self.maximum_distance = float(
            self.config["max_score"]
        )

        self.minimum_margin = float(
            self.config["min_margin"]
        )

        self.minimum_hand_coverage = 0.70

        self.minimum_shoulder_coverage = 0.70

        self.model_name = "Wrist-DTW Hybrid"

        if self.class_names != reference_classes:

            raise ValueError(
                "Hybrid class mapping mismatch."
            )

        if self.config["input_shape"] != [32, 106]:

            raise ValueError(
                "Hybrid input shape mismatch."
            )

        if not np.array_equal(
            np.unique(self.labels),
            np.arange(len(self.class_names))
        ):

            raise ValueError(
                "Invalid hybrid reference labels."
            )

        n = len(self.labels)

        if self.wrist_features.shape != (n, 1440):

            raise ValueError(
                "Invalid wrist reference shape."
            )

        if self.dtw_sequences.shape != (n, 32, 43):

            raise ValueError(
                "Invalid DTW reference shape."
            )

        if not np.isfinite(
            self.wrist_features
        ).all():

            raise ValueError(
                "Invalid wrist reference values."
            )

        if not np.isfinite(
            self.dtw_sequences
        ).all():

            raise ValueError(
                "Invalid DTW reference values."
            )

        parameters = np.array([
            self.maximum_distance,
            self.minimum_margin,
            self.wrist_weight,
            self.dtw_weight
        ])

        if not np.isfinite(parameters).all():

            raise ValueError(
                "Invalid hybrid parameters."
            )

        if (
            self.maximum_distance <= 0
            or self.minimum_margin < 0
            or self.wrist_weight < 0
            or self.dtw_weight < 0
            or not np.isclose(
                self.wrist_weight + self.dtw_weight,
                1.0
            )
        ):

            raise ValueError(
                "Invalid hybrid configuration."
            )

        print("\nCueIn Hybrid V2 loaded.")

        print(
            f"Reference samples: {n}"
        )

        print(
            f"Maximum score: "
            f"{self.maximum_distance:.8f}"
        )

        print(
            f"Minimum margin: "
            f"{self.minimum_margin:.8f}"
        )


    def normalized_class_scores(self, distances):

        scores = np.array([
            distances[self.labels == c].min()
            for c in range(len(self.class_names))
        ])

        scale = max(
            float(np.median(scores)),
            1e-8
        )

        return scores / scale


    def calculate_scores(self, sequence):

        wrist = make_features(
            sequence,
            "wrist_relative"
        )

        hand, valid = dominant_hand(sequence)

        motion = np.column_stack([
            hand.reshape(32, 42),
            valid.astype(float) * 0.25
        ])

        wrist_distances = np.linalg.norm(
            self.wrist_features - wrist,
            axis=1
        )

        dtw_distances = np.array([
            dtw_distance(
                motion,
                reference,
                window=self.dtw_window
            )
            for reference in self.dtw_sequences
        ])

        wrist_scores = (
            self.normalized_class_scores(
                wrist_distances
            )
        )

        dtw_scores = (
            self.normalized_class_scores(
                dtw_distances
            )
        )

        combined = (
            self.wrist_weight * wrist_scores
            + self.dtw_weight * dtw_scores
        )

        return combined


    def predict(self, sequence):

        sequence = np.asarray(
            sequence,
            dtype=np.float32
        )

        # Reuse the original input validation.
        self.validate_sequence(sequence)

        effective_presence = (
            (sequence[:, 96:98] == 1)
            | (sequence[:, 98:100] == 1)
        )

        hand_coverage = float(
            effective_presence.any(axis=1).mean()
        )

        shoulder_coverage = float(
            (sequence[:, 100:102] == 1)
            .all(axis=1).mean()
        )

        result = {
            "status": "uncertain",
            "predicted_sign": None,
            "distance": None,
            "distance_threshold": (
                self.maximum_distance
            ),
            "margin": None,
            "margin_threshold": (
                self.minimum_margin
            ),
            "hand_coverage": hand_coverage,
            "shoulder_coverage": shoulder_coverage,
            "model": self.model_name,
            "model_version": "2.0-experimental",
            "experimental": True,
            "message": ""
        }

        if (
            hand_coverage
            < self.minimum_hand_coverage
            or shoulder_coverage
            < self.minimum_shoulder_coverage
        ):

            result["status"] = (
                "insufficient_landmarks"
            )

            result["message"] = (
                "Please keep your signing hand "
                "and both shoulders visible."
            )

            return result

        scores = self.calculate_scores(sequence)

        if not np.isfinite(scores).all():

            result["message"] = (
                "Unable to calculate reliable "
                "recognition scores. Try again."
            )

            return result

        ranking = np.argsort(scores)

        best = int(ranking[0])

        second = int(ranking[1])

        best_score = float(scores[best])

        margin = float(
            scores[second] - scores[best]
        )

        result["distance"] = best_score

        result["margin"] = margin

        result["candidate_sign"] = (
            self.class_names[best]
        )

        result["second_choice"] = (
            self.class_names[second]
        )

        result["class_scores"] = {
            name: float(scores[i])
            for i, name in enumerate(
                self.class_names
            )
        }

        if best_score > self.maximum_distance:

            result["message"] = (
                "The movement did not closely "
                "match the available signs. "
                "Please try again."
            )

            return result

        if margin < self.minimum_margin:

            result["message"] = (
                "The movement matched multiple "
                "signs. Please try again."
            )

            return result

        result["status"] = "recognized"

        result["predicted_sign"] = (
            self.class_names[best]
        )

        result["message"] = (
            f"Recognized sign: "
            f"{self.class_names[best].title()}"
        )

        return result
