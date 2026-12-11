"""
Step 2: train a classifier on gestures.csv and save it as gesture_model.joblib.
"""

import csv
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
DATA_PATH = HERE / "gestures.csv"
MODEL_OUT = HERE / "gesture_model.joblib"

# Train on rotated copies too, so a gesture is still recognised when the hand is
# tilted or the wrist is turned.
ROTATED_COPIES = 10
MAX_ROTATION = 90      # degrees of sideways tilt, either way
MAX_TURN = 40          # degrees of wrist turn, either way
ASPECT = 16 / 9        # webcam width / height


def load_data():
    labels, rows = [], []
    with open(DATA_PATH) as f:
        for row in csv.reader(f):
            if row:
                labels.append(row[0])
                rows.append([float(v) for v in row[1:]])
    return np.array(rows, dtype=np.float32), np.array(labels)


def rotate(X, degrees):
    """Rotate each sample (a row of to_features numbers) by its own angle."""
    pts = X.reshape(-1, 21, 3).copy()
    a = np.radians(degrees)[:, None]
    # x and y are fractions of the picture's width and height, so undo the
    # stretch before rotating and put it back afterwards.
    x, y = pts[..., 0] * ASPECT, pts[..., 1].copy()
    pts[..., 0] = (x * np.cos(a) - y * np.sin(a)) / ASPECT
    pts[..., 1] = x * np.sin(a) + y * np.cos(a)
    # Same scaling as to_features: wrist -> middle-finger base is 1
    size = np.linalg.norm(pts[:, 9, :2], axis=1)
    return (pts / size[:, None, None]).reshape(len(X), -1)


def turn(X, degrees):
    """Turn each sample (a row of to_features numbers) as if rotating the wrist."""
    pts = X.reshape(-1, 21, 3).copy()
    a = np.radians(degrees)[:, None]
    x, z = pts[..., 0].copy(), pts[..., 2].copy()
    pts[..., 0] = x * np.cos(a) + z * np.sin(a)
    pts[..., 2] = z * np.cos(a) - x * np.sin(a)
    return pts.reshape(len(X), -1)  # rotate() rescales it afterwards


def add_rotations(X, y):
    rng = np.random.default_rng(42)
    copies = [rotate(turn(X, rng.uniform(-MAX_TURN, MAX_TURN, len(X))),
                     rng.uniform(-MAX_ROTATION, MAX_ROTATION, len(X)))
              for _ in range(ROTATED_COPIES)]
    return np.vstack([X, *copies]), np.tile(y, ROTATED_COPIES + 1)


def main():
    X, y = load_data()
    print(f"{len(X)} samples, {X.shape[1]} features")
    print("Per gesture:", {g: int((y == g).sum()) for g in np.unique(y)})

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    model = make_pipeline(
        StandardScaler(),
        # No early_stopping: it quits as soon as accuracy levels off, which leaves
        # the model right but too unsure to pass MIN_CONFIDENCE in run.py.
        MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=1000, random_state=42),
    )
    model.fit(*add_rotations(X_train, y_train))

    pred = model.predict(X_test)
    print("\nTest results:")
    print(classification_report(y_test, pred))
    labels = model.classes_
    print("Confusion matrix (rows = true, columns = predicted):")
    print("labels:", [str(l) for l in labels])
    print(confusion_matrix(y_test, pred, labels=labels))

    # Retrain on everything before saving, so no data is wasted
    model.fit(*add_rotations(X, y))
    joblib.dump(model, MODEL_OUT)
    print(f"\nSaved model to {MODEL_OUT}")


if __name__ == "__main__":
    main()
