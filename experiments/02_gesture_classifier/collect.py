"""
Step 1: record training data.

Press a number key to start recording that gesture, press it again (or space)
to stop. Every frame with a hand is saved as one row in gestures.csv.
Press q to quit. Running it again adds to the same file.

    0 = open_palm, 1 = ok, 2 = fist, ... (see GESTURES in hand_utils.py)
"""

import csv
from collections import Counter
from pathlib import Path

import cv2

from hand_utils import GESTURES, detect, draw_hand, make_detector, put_text, to_features, Clock

DATA_PATH = Path(__file__).resolve().parent / "gestures.csv"


def load_counts():
    if not DATA_PATH.exists():
        return Counter()
    with open(DATA_PATH) as f:
        return Counter(row[0] for row in csv.reader(f) if row)


def main():
    counts = load_counts()
    recording = None  # index of the gesture being recorded, or None

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Could not open the webcam.")
        return

    clock = Clock()
    with make_detector() as detector, open(DATA_PATH, "a", newline="") as f:
        writer = csv.writer(f)
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)

            landmarks, handedness = detect(detector, clock, frame)
            if landmarks is not None:
                draw_hand(frame, landmarks)
                if recording is not None:
                    label = GESTURES[recording]
                    writer.writerow([label, *to_features(landmarks, handedness).round(5)])
                    counts[label] += 1

            # Show status
            if recording is None:
                put_text(frame, "Not recording - press 0-%d" % (len(GESTURES) - 1), 30)
            else:
                put_text(frame, "REC: " + GESTURES[recording], 30, (0, 0, 255))
            for i, g in enumerate(GESTURES):
                put_text(frame, f"{i}: {g} ({counts[g]})", 60 + 25 * i, (255, 255, 255))

            cv2.imshow("Collect gestures (q to quit)", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord(" "):
                recording = None
            elif ord("0") <= key <= ord("9"):
                i = key - ord("0")
                if i < len(GESTURES):
                    recording = None if recording == i else i

    cap.release()
    cv2.destroyAllWindows()
    print("Saved samples:", dict(counts))


if __name__ == "__main__":
    main()
