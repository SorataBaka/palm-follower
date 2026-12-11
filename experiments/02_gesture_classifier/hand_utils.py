"""Shared helpers: load the MediaPipe hand model, turn landmarks into features, draw."""

import time
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)
# Shared with the other experiments
MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "hand_landmarker.task"

# Edit this list to choose your gestures. Key "0" records the first one, "1" the second, ...
GESTURES = ["open_palm", "ok", "fist", "point", "peace", "thumbs_up"]

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]


def make_detector():
    """Download the hand model if needed and return a detector for one hand."""
    if not MODEL_PATH.exists():
        print("Downloading hand model (about 8 MB)...")
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        # Download to a separate file and rename it only once it's complete, so an
        # interrupted download can't leave a broken model behind
        partial = MODEL_PATH.with_suffix(".part")
        urllib.request.urlretrieve(MODEL_URL, partial)
        partial.rename(MODEL_PATH)
    options = vision.HandLandmarkerOptions(
        base_options=mp_tasks.BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
    )
    return vision.HandLandmarker.create_from_options(options)


class Clock:
    """Video mode needs a timestamp (ms) that always goes up."""

    def __init__(self):
        self.start = time.monotonic()
        self.last = -1

    def now_ms(self):
        ts = max(int((time.monotonic() - self.start) * 1000), self.last + 1)
        self.last = ts
        return ts


def detect_all(detector, clock, frame_bgr):
    """Return MediaPipe's full result, including 3D world landmarks."""
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    return detector.detect_for_video(image, clock.now_ms())


def detect(detector, clock, frame_bgr):
    """
    Return (landmarks, handedness_label) for the first hand, or (None, None).

    collect.py and run.py both pass mirrored frames, so the label is the opposite
    of your real hand. That is fine for to_features, which only needs the label to
    be consistent, but don't use it to tell your left hand from your right.
    """
    result = detect_all(detector, clock, frame_bgr)
    if not result.hand_landmarks:
        return None, None
    return result.hand_landmarks[0], result.handedness[0][0].category_name


def to_features(landmarks, handedness):
    """
    Turn 21 landmarks into 63 numbers that don't depend on where the hand is
    in the picture, how big it looks, or which hand it is.
    """
    pts = np.array([[lm.x, lm.y, lm.z] for lm in landmarks], dtype=np.float32)
    pts -= pts[0]                                   # wrist becomes (0, 0, 0)
    if handedness == "Left":
        pts[:, 0] *= -1                             # mirror left hand to look like a right hand
    size = np.linalg.norm(pts[9, :2])               # wrist -> middle-finger base
    if size > 0:
        pts /= size                                 # same scale near or far
    return pts.flatten()


def palm_tilt(landmarks, frame):
    """
    Degrees the hand leans from straight up, like a steering wheel:
    0 = fingers up, +90 = fingers pointing right on screen, -90 = left.

    This is tilt in the picture plane only. Turning the palm to face sideways
    or leaning it toward the camera is not measured.
    """
    h, w = frame.shape[:2]
    wrist, middle_base = landmarks[0], landmarks[9]
    # Convert to pixels first: x and y are scaled differently in a wide picture.
    dx = (middle_base.x - wrist.x) * w
    dy = (middle_base.y - wrist.y) * h
    return float(np.degrees(np.arctan2(dx, -dy)))


def palm_facing(landmarks, frame):
    """
    Degrees the palm is turned sideways by rotating the wrist:
    0 = facing the camera, +90 = facing right on screen, -90 = left.

    This depends on MediaPipe's depth estimate, so it is only approximate, and it
    tends to read lower than the real angle. Don't switch to the "world" landmarks:
    in a test recording they gave the same angle for facing forward and facing right.
    """
    h, w = frame.shape[:2]
    # Convert to pixels; z uses the same scale as x
    wrist, index_base, pinky_base = (
        np.array([landmarks[i].x * w, landmarks[i].y * h, landmarks[i].z * w])
        for i in (0, 5, 17))
    # The direction pointing straight out of the palm
    out = np.cross(index_base - wrist, pinky_base - wrist)
    if out[2] > 0:  # pick the side of the hand we can see (negative z = toward camera)
        out = -out
    return float(np.degrees(np.arctan2(out[0], -out[2])))


def draw_hand(frame, landmarks):
    h, w = frame.shape[:2]
    points = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, points[a], points[b], (255, 255, 255), 2)
    for x, y in points:
        cv2.circle(frame, (x, y), 4, (0, 0, 255), -1)


def put_text(frame, text, y, color=(0, 255, 255)):
    cv2.putText(frame, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
