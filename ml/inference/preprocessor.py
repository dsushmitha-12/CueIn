
import numpy as np


class CueInPreprocessor:

    RAW_FEATURES = 158
    OUTPUT_FEATURES = 106
    TARGET_FRAMES = 32

    BUFFER_MS = 100
    MAX_GAP_FRAMES = 3
    MAX_BRIDGE_MS = 180
    MIN_SHOULDER_WIDTH = 0.01

    # ================================================
    # 1. VALIDATE RAW INPUT
    # ================================================

    def validate_input(
        self, features, timestamps, width, height
    ):

        features = np.asarray(
            features, dtype=np.float32
        ).copy()

        timestamps = np.asarray(
            timestamps, dtype=np.float64
        ).copy()

        if (
            features.ndim != 2
            or features.shape[1] != self.RAW_FEATURES
            or len(features) < 5
        ):
            raise ValueError(
                "Expected at least 5 frames with 158 features."
            )

        if not np.isfinite(features).all():
            raise ValueError("Invalid landmark values.")

        if timestamps.shape != (len(features),):
            raise ValueError("Timestamp count mismatch.")

        if not np.isfinite(timestamps).all():
            raise ValueError("Invalid timestamps.")

        if np.any(np.diff(timestamps) <= 0):
            raise ValueError(
                "Timestamps must be strictly increasing."
            )

        if (
            not np.isfinite(width)
            or not np.isfinite(height)
            or width <= 0
            or height <= 0
        ):
            raise ValueError("Invalid video dimensions.")

        if not np.isin(
            features[:, 150:158], [0, 1]
        ).all():
            raise ValueError("Invalid landmark masks.")

        timestamps -= timestamps[0]

        return features, timestamps

    # ================================================
    # 2. TRIM SIGNING SEQUENCE
    # ================================================

    def trim_sequence(self, features, timestamps):

        hand_detected = (
            features[:, 150:152].sum(axis=1) > 0
        )

        detected = np.flatnonzero(hand_detected)

        if len(detected) == 0:
            raise ValueError(
                "No hands detected in the recording."
            )

        first = int(detected[0])
        last = int(detected[-1])

        start = int(np.searchsorted(
            timestamps,
            timestamps[first] - self.BUFFER_MS,
            side="left"
        ))

        end = int(np.searchsorted(
            timestamps,
            timestamps[last] + self.BUFFER_MS,
            side="right"
        ))

        trimmed_features = features[start:end].copy()
        trimmed_timestamps = timestamps[start:end].copy()

        trimmed_timestamps -= trimmed_timestamps[0]

        if len(trimmed_features) < 5:
            raise ValueError(
                "Signing sequence is too short."
            )

        return (
            trimmed_features,
            trimmed_timestamps,
            start,
            end
        )

    # ================================================
    # 3. HANDLE MISSING HAND LANDMARKS
    # ================================================

    def find_missing_intervals(self, presence):

        intervals = []
        index = 0

        while index < len(presence):

            if presence[index]:
                index += 1
                continue

            start = index

            while (
                index < len(presence)
                and not presence[index]
            ):
                index += 1

            intervals.append((start, index))

        return intervals

    def interpolate_hand(
        self,
        features,
        timestamps,
        coordinate_start,
        coordinate_end,
        presence_index
    ):

        presence = features[:, presence_index] == 1

        interpolated = np.zeros(
            len(features), dtype=bool
        )

        for start, end in self.find_missing_intervals(
            presence
        ):

            if start == 0 or end == len(features):
                continue

            if end - start > self.MAX_GAP_FRAMES:
                continue

            previous_index = start - 1
            next_index = end

            if not (
                presence[previous_index]
                and presence[next_index]
            ):
                continue

            previous_time = timestamps[previous_index]
            next_time = timestamps[next_index]

            difference = next_time - previous_time

            if (
                difference <= 0
                or difference > self.MAX_BRIDGE_MS
            ):
                continue

            previous_coordinates = features[
                previous_index,
                coordinate_start:coordinate_end
            ].copy()

            next_coordinates = features[
                next_index,
                coordinate_start:coordinate_end
            ].copy()

            for frame_index in range(start, end):

                alpha = (
                    timestamps[frame_index]
                    - previous_time
                ) / difference

                features[
                    frame_index,
                    coordinate_start:coordinate_end
                ] = (
                    (1 - alpha) * previous_coordinates
                    + alpha * next_coordinates
                )

                interpolated[frame_index] = True

        return interpolated

    def clean_sequence(self, features, timestamps):

        features = features.copy()

        original_presence = (
            features[:, 150:152] == 1
        ).copy()

        left_interpolated = self.interpolate_hand(
            features, timestamps, 0, 63, 150
        )

        right_interpolated = self.interpolate_hand(
            features, timestamps, 63, 126, 151
        )

        interpolation_mask = np.column_stack([
            left_interpolated,
            right_interpolated
        ])

        effective_presence = (
            original_presence | interpolation_mask
        )

        return (
            features,
            original_presence,
            interpolation_mask,
            effective_presence
        )

    # ================================================
    # 4. SPATIAL NORMALIZATION
    # ================================================

    def normalize_space(
        self,
        features,
        timestamps,
        original_presence,
        interpolation_mask,
        effective_presence,
        width,
        height
    ):

        frame_count = len(features)
        aspect_ratio = width / height

        left_xy = features[:, 0:63].reshape(
            frame_count, 21, 3
        )[:, :, :2].copy()

        right_xy = features[:, 63:126].reshape(
            frame_count, 21, 3
        )[:, :, :2].copy()

        pose_xy = features[:, 126:144].reshape(
            frame_count, 6, 3
        )[:, :, :2].copy()

        pose_validity = features[:, 152:158] == 1

        left_xy[:, :, 0] *= aspect_ratio
        right_xy[:, :, 0] *= aspect_ratio
        pose_xy[:, :, 0] *= aspect_ratio

        shoulder_validity = (
            pose_validity[:, 0]
            & pose_validity[:, 1]
        )

        shoulder_widths = np.linalg.norm(
            pose_xy[:, 0] - pose_xy[:, 1],
            axis=1
        )

        valid_reference = (
            shoulder_validity
            & np.isfinite(shoulder_widths)
            & (
                shoulder_widths
                > self.MIN_SHOULDER_WIDTH
            )
        )

        valid_indices = np.flatnonzero(
            valid_reference
        )

        if len(valid_indices) == 0:
            raise ValueError(
                "No valid shoulder reference frames."
            )

        reference_scale = float(np.median(
            shoulder_widths[valid_reference]
        ))

        shoulder_centers = (
            pose_xy[:, 0] + pose_xy[:, 1]
        ) / 2

        reference_centers = np.zeros(
            (frame_count, 2),
            dtype=np.float32
        )

        for coordinate in range(2):

            reference_centers[:, coordinate] = np.interp(
                timestamps,
                timestamps[valid_indices],
                shoulder_centers[
                    valid_indices, coordinate
                ]
            )

        normalized_left = (
            left_xy - reference_centers[:, None, :]
        ) / reference_scale

        normalized_right = (
            right_xy - reference_centers[:, None, :]
        ) / reference_scale

        normalized_pose = (
            pose_xy - reference_centers[:, None, :]
        ) / reference_scale

        normalized_left[
            ~effective_presence[:, 0]
        ] = 0

        normalized_right[
            ~effective_presence[:, 1]
        ] = 0

        normalized_pose[~pose_validity] = 0

        normalized_features = np.concatenate([
            normalized_left.reshape(frame_count, 42),
            normalized_right.reshape(frame_count, 42),
            normalized_pose.reshape(frame_count, 12),
            original_presence.astype(np.float32),
            interpolation_mask.astype(np.float32),
            pose_validity.astype(np.float32)
        ], axis=1).astype(np.float32)

        return (
            normalized_features,
            pose_validity,
            valid_reference,
            reference_scale
        )

    # ================================================
    # 5. TEMPORAL NORMALIZATION
    # ================================================

    def get_resampling_indices(
        self, timestamps, target_timestamps
    ):

        right = np.searchsorted(
            timestamps,
            target_timestamps,
            side="left"
        )

        right = np.clip(
            right, 0, len(timestamps) - 1
        )

        left = np.maximum(right - 1, 0)

        exact = np.isclose(
            timestamps[right],
            target_timestamps,
            atol=1e-8,
            rtol=0
        )

        left[exact] = right[exact]

        left_times = timestamps[left]
        right_times = timestamps[right]

        intervals = right_times - left_times

        alpha = np.zeros(
            len(target_timestamps),
            dtype=np.float64
        )

        valid = intervals > 0

        alpha[valid] = (
            target_timestamps[valid]
            - left_times[valid]
        ) / intervals[valid]

        alpha = np.clip(alpha, 0, 1)

        nearest = np.where(
            alpha <= 0.5, left, right
        )

        return left, right, nearest, alpha

    def resample_coordinates(
        self,
        coordinates,
        validity,
        left,
        right,
        nearest,
        alpha
    ):

        output = np.zeros(
            (len(alpha), coordinates.shape[1]),
            dtype=np.float32
        )

        output_validity = validity[nearest].copy()

        for index in range(len(alpha)):

            if not output_validity[index]:
                continue

            l = left[index]
            r = right[index]
            n = nearest[index]

            if validity[l] and validity[r]:

                weight = alpha[index]

                output[index] = (
                    (1 - weight) * coordinates[l]
                    + weight * coordinates[r]
                )

            else:

                output[index] = coordinates[n]

        return output, output_validity

    def normalize_time(
        self,
        features,
        timestamps,
        original_presence,
        interpolation_mask,
        effective_presence,
        pose_validity
    ):

        timestamps = timestamps.astype(np.float64)

        target_timestamps = np.linspace(
            timestamps[0],
            timestamps[-1],
            self.TARGET_FRAMES
        )

        left, right, nearest, alpha = (
            self.get_resampling_indices(
                timestamps,
                target_timestamps
            )
        )

        left_hand, left_validity = (
            self.resample_coordinates(
                features[:, 0:42],
                effective_presence[:, 0],
                left, right, nearest, alpha
            )
        )

        right_hand, right_validity = (
            self.resample_coordinates(
                features[:, 42:84],
                effective_presence[:, 1],
                left, right, nearest, alpha
            )
        )

        pose_coordinates = np.zeros(
            (self.TARGET_FRAMES, 12),
            dtype=np.float32
        )

        new_pose_validity = np.zeros(
            (self.TARGET_FRAMES, 6),
            dtype=bool
        )

        for point_index in range(6):

            start = 84 + point_index * 2
            end = start + 2

            point, validity = self.resample_coordinates(
                features[:, start:end],
                pose_validity[:, point_index],
                left, right, nearest, alpha
            )

            pose_coordinates[
                :, point_index * 2:point_index * 2 + 2
            ] = point

            new_pose_validity[:, point_index] = validity

        new_original_presence = (
            original_presence[nearest].copy()
        )

        new_interpolation_mask = (
            interpolation_mask[nearest].copy()
        )

        new_effective_presence = np.column_stack([
            left_validity,
            right_validity
        ])

        output = np.concatenate([
            left_hand,
            right_hand,
            pose_coordinates,
            new_original_presence.astype(np.float32),
            new_interpolation_mask.astype(np.float32),
            new_pose_validity.astype(np.float32)
        ], axis=1).astype(np.float32)

        if not np.array_equal(
            new_effective_presence,
            new_original_presence
            | new_interpolation_mask
        ):
            raise ValueError(
                "Inconsistent output hand masks."
            )

        return (
            output,
            target_timestamps,
            new_effective_presence,
            new_pose_validity
        )

    # ================================================
    # 6. COMPLETE PREPROCESSING PIPELINE
    # ================================================

    def preprocess(
        self,
        features,
        timestamps_ms,
        width,
        height
    ):

        features, timestamps = self.validate_input(
            features,
            timestamps_ms,
            width,
            height
        )

        original_frames = len(features)

        (
            trimmed_features,
            trimmed_timestamps,
            trim_start,
            trim_end
        ) = self.trim_sequence(
            features,
            timestamps
        )

        (
            cleaned_features,
            original_presence,
            interpolation_mask,
            effective_presence
        ) = self.clean_sequence(
            trimmed_features,
            trimmed_timestamps
        )

        (
            normalized_features,
            pose_validity,
            reference_validity,
            reference_scale
        ) = self.normalize_space(
            cleaned_features,
            trimmed_timestamps,
            original_presence,
            interpolation_mask,
            effective_presence,
            width,
            height
        )

        (
            output,
            target_timestamps,
            final_hand_presence,
            final_pose_validity
        ) = self.normalize_time(
            normalized_features,
            trimmed_timestamps,
            original_presence,
            interpolation_mask,
            effective_presence,
            pose_validity
        )

        if output.shape != (
            self.TARGET_FRAMES,
            self.OUTPUT_FEATURES
        ):
            raise ValueError("Unexpected output shape.")

        if not np.isfinite(output).all():
            raise ValueError("Invalid processed values.")

        metadata = {
            "original_frames": original_frames,
            "trimmed_frames": len(trimmed_features),
            "output_frames": self.TARGET_FRAMES,
            "features_per_frame": self.OUTPUT_FEATURES,
            "trim_start_frame": trim_start,
            "trim_end_exclusive": trim_end,
            "interpolated_hand_observations": int(
                interpolation_mask.sum()
            ),
            "reference_scale": reference_scale,
            "reference_coverage": float(
                reference_validity.mean()
            ),
            "hand_coverage": float(
                final_hand_presence.any(axis=1).mean()
            ),
            "shoulder_coverage": float(
                final_pose_validity[:, :2]
                .all(axis=1).mean()
            ),
            "duration_seconds": float(
                (
                    target_timestamps[-1]
                    - target_timestamps[0]
                ) / 1000
            )
        }

        return output, metadata
