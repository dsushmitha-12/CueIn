
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import balanced_accuracy_score

ROOT = Path(__file__).resolve().parents[2]


def dominant_hand(sequence):
    left = sequence[:, :42].reshape(32, 21, 2)
    right = sequence[:, 42:84].reshape(32, 21, 2)

    left_valid = (sequence[:, 96] > 0.5) | (
        sequence[:, 98] > 0.5
    )
    right_valid = (sequence[:, 97] > 0.5) | (
        sequence[:, 99] > 0.5
    )

    if left_valid.sum() > right_valid.sum():
        hand = left.copy()
        hand[:, :, 0] *= -1
        valid = left_valid
    else:
        hand = right.copy()
        valid = right_valid

    hand[~valid] = 0
    return hand, valid


def make_features(sequence, mode):
    if mode == "baseline":
        return sequence.flatten()

    hand, valid = dominant_hand(sequence)

    if mode == "dominant_hand":
        return np.concatenate([
            hand.flatten(),
            valid.astype(float) * 0.25
        ])

    wrist = hand[:, 0].copy()
    relative = hand - hand[:, :1]

    palm_size = np.linalg.norm(
        relative[:, 9], axis=1
    )

    usable = valid & (palm_size > 1e-5)

    shape = np.divide(
        relative,
        palm_size[:, None, None],
        out=np.zeros_like(relative),
        where=usable[:, None, None]
    )

    if mode == "wrist_relative":
        return np.concatenate([
            shape.flatten(),
            wrist.flatten(),
            valid.astype(float) * 0.25
        ])

    trajectory = wrist.copy()

    if valid.any():
        trajectory[valid] -= wrist[valid][0]

    trajectory[~valid] = 0

    motion = np.diff(wrist, axis=0)
    motion[~(valid[1:] & valid[:-1])] = 0

    return np.concatenate([
        shape.flatten(),
        trajectory.flatten() * 2,
        motion.flatten() * 2,
        valid.astype(float) * 0.25
    ])


def dtw_distance(a, b, window=5):
    n, m = len(a), len(b)

    costs = np.full((n + 1, m + 1), np.inf)
    costs[0, 0] = 0

    for i in range(1, n + 1):
        for j in range(
            max(1, i - window),
            min(m, i + window) + 1
        ):
            cost = np.linalg.norm(a[i - 1] - b[j - 1])

            costs[i, j] = cost + min(
                costs[i - 1, j],
                costs[i, j - 1],
                costs[i - 1, j - 1]
            )

    return costs[n, m] / (n + m)


def evaluate(X, y, groups, names):
    rows = []
    errors = []

    modes = [
        "baseline",
        "dominant_hand",
        "wrist_relative",
        "relative_motion",
        "dominant_hand_dtw"
    ]

    for mode in modes:
        print(f"Evaluating {mode}...")

        if mode == "dominant_hand_dtw":
            sequences = []

            for sequence in X:
                hand, valid = dominant_hand(sequence)

                sequences.append(
                    np.column_stack([
                        hand.reshape(32, 42),
                        valid.astype(float) * 0.25
                    ])
                )

            F = np.asarray(sequences)

        else:
            F = np.asarray([
                make_features(sequence, mode)
                for sequence in X
            ])

        predictions = np.full(len(y), -1)

        for train, test in LeaveOneGroupOut().split(
            X, y, groups
        ):
            assert not (
                set(groups[train]) & set(groups[test])
            )

            for index in test:
                if mode == "dominant_hand_dtw":
                    distances = np.array([
                        dtw_distance(F[index], F[j])
                        for j in train
                    ])
                else:
                    distances = np.linalg.norm(
                        F[train] - F[index],
                        axis=1
                    )

                nearest = train[np.argmin(distances)]
                predictions[index] = y[nearest]

                if predictions[index] != y[index]:
                    errors.append({
                        "model": mode,
                        "sample_index": index,
                        "signer_id": groups[index],
                        "actual": names[y[index]],
                        "predicted": names[y[nearest]],
                        "nearest_sample_index": nearest,
                        "nearest_signer": groups[nearest],
                        "distance": float(distances.min())
                    })

        row = {
            "model": mode,
            "correct": int((predictions == y).sum()),
            "accuracy": 100 * (predictions == y).mean(),
            "balanced_accuracy": (
                100 * balanced_accuracy_score(
                    y, predictions
                )
            )
        }

        for i, name in enumerate(names):
            row[str(name)] = (
                100 * (predictions[y == i] == i).mean()
            )

        rows.append(row)

    return pd.DataFrame(rows), pd.DataFrame(errors)


def main():
    dataset_path = (
        ROOT / "data/training/cuein_dataset.npz"
    )

    with np.load(
        dataset_path, allow_pickle=False
    ) as data:
        X = data["X"]
        y = data["y"]
        groups = data["signer_ids"]
        names = data["class_names"]

    assert X.shape[1:] == (32, 106)
    assert np.isfinite(X).all()

    report, errors = evaluate(X, y, groups, names)

    output = ROOT / "ml/evaluation/motion_experiments"
    output.mkdir(parents=True, exist_ok=True)

    report.to_csv(
        output / "comparison.csv", index=False
    )

    errors.to_csv(
        output / "prediction_errors.csv", index=False
    )

    print("\n" + "=" * 65)
    print("MOTION NORMALIZATION COMPARISON")
    print("=" * 65)

    print(report.round(2).to_string(index=False))

    print("\nHELLO AND NO PREDICTION ERRORS")

    if not errors.empty:
        print(
            errors[
                errors["actual"].isin(["hello", "no"])
            ].round(4).to_string(index=False)
        )

    print("\nHELLO SAMPLE DIAGNOSTICS")

    for i in np.where(y == list(names).index("hello"))[0]:
        hand, valid = dominant_hand(X[i])

        print(
            f"Sample {i}, signer {groups[i]}, "
            f"dominant hand coverage: "
            f"{100 * valid.mean():.2f}%"
        )

    print(f"\nReports saved to: {output}")
    print("Existing production model unchanged.")
    print("MOTION NORMALIZATION EXPERIMENT COMPLETED")


if __name__ == "__main__":
    main()
