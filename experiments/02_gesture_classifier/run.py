"""
Step 3: recognize gestures live from the webcam.

A gesture is only "confirmed" when the model is confident and it stays the
same for several frames in a row, so the robot won't twitch. Once confirmed, it
is held through brief glitches and only dropped after a few bad frames in a row.
While open_palm is confirmed, it also shows which way the palm tilts and how far.
Press q to quit.
"""

from collections import deque
from pathlib import Path

import cv2
import joblib

from hand_utils import Clock, detect, draw_hand, make_detector, palm_tilt, put_text, to_features

MODEL_PATH = Path(__file__).resolve().parent / "gesture_model.joblib"
MIN_CONFIDENCE = 0.8   # ignore guesses below this
STABLE_FRAMES = 10     # matching frames in a row needed to confirm a gesture
RELEASE_FRAMES = 5     # other frames in a row needed to drop it again
TILT_SMOOTHING = 0.3   # 1 = raw angle, lower = steadier but slower
STRAIGHT_WITHIN = 10   # degrees either side of upright that count as straight


class GestureFilter:
    """Turns noisy per-frame guesses into a steady confirmed gesture (or None)."""

    def __init__(self):
        self.history = deque(maxlen=STABLE_FRAMES)
        self.confirmed = None
        self.misses = 0  # frames in a row that didn't match the confirmed gesture

    def update(self, guess):
        self.history.append(guess)
        self.misses = 0 if guess == self.confirmed else self.misses + 1

        if self.misses >= RELEASE_FRAMES:
            self.confirmed = None
        if guess is not None and self.history.count(guess) == STABLE_FRAMES:
            self.confirmed = guess
            self.misses = 0
        return self.confirmed


def describe_tilt(tilt):
    if abs(tilt) <= STRAIGHT_WITHIN:
        return f"straight ({tilt:+.0f} deg)"
    return f"{'right' if tilt > 0 else 'left'} {abs(tilt):.0f} deg"


def main():
    model = joblib.load(MODEL_PATH)
    gesture_filter = GestureFilter()
    confirmed = None
    tilt = None  # smoothed palm angle in degrees, only while open_palm is confirmed

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Could not open the webcam.")
        return

    clock = Clock()
    with make_detector() as detector:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)

            landmarks, handedness = detect(detector, clock, frame)
            guess, conf = None, 0.0
            if landmarks is not None:
                draw_hand(frame, landmarks)
                probs = model.predict_proba([to_features(landmarks, handedness)])[0]
                best = probs.argmax()
                conf = probs[best]
                if conf >= MIN_CONFIDENCE:
                    guess = model.classes_[best]

            new_confirmed = gesture_filter.update(guess)
            if new_confirmed != confirmed:
                confirmed = new_confirmed
                if confirmed:
                    print("Gesture:", confirmed)   # <- send the robot command here later

            if confirmed != "open_palm":
                tilt = None
            elif guess == "open_palm":  # skip glitch frames and keep the last angle
                angle = palm_tilt(landmarks, frame)
                tilt = angle if tilt is None else tilt + TILT_SMOOTHING * (angle - tilt)

            put_text(frame, f"guess: {guess or '-'} ({conf:.2f})", 30, (255, 255, 255))
            put_text(frame, f"confirmed: {confirmed or '-'}", 60)
            if tilt is not None:
                put_text(frame, f"palm: {describe_tilt(tilt)}", 90, (0, 255, 0))

            cv2.imshow("Gesture recognizer (q to quit)", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
