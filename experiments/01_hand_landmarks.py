"""Experiment 01: draw MediaPipe hand landmarks on a live webcam feed.

Run from the media_robotics folder:
    uv run experiments/01_hand_landmarks.py
    uv run experiments/01_hand_landmarks.py --camera 1

Press q or Esc in the video window to quit.
"""

import argparse
import time
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions, vision

MODEL_PATH = Path(__file__).parent / "models" / "hand_landmarker.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
WINDOW = "01 - hand landmarks (q to quit)"


def ensure_model():
    """Download the model on first run (about 8 MB)."""
    if MODEL_PATH.exists():
        return
    print("Downloading hand landmarker model...")
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    partial = MODEL_PATH.with_suffix(".part")
    urllib.request.urlretrieve(MODEL_URL, partial)
    partial.rename(MODEL_PATH)


def create_landmarker(num_hands):
    return vision.HandLandmarker.create_from_options(
        vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(MODEL_PATH)),
            # VIDEO mode tracks hands between frames, so it is faster and
            # steadier than detecting from scratch on every frame.
            running_mode=vision.RunningMode.VIDEO,
            num_hands=num_hands,
        )
    )


def detect(landmarker, frame, timestamp_ms):
    # OpenCV gives BGR, MediaPipe expects RGB.
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    return landmarker.detect_for_video(image, timestamp_ms)


def draw_hands(frame, result):
    """Draw landmarks, connections and a left/right label on a mirrored frame."""
    height, width = frame.shape[:2]
    for landmarks, handedness in zip(result.hand_landmarks, result.handedness):
        # Landmark x/y are normalised to 0..1, so scale them to pixels.
        # 1 - x because the frame was mirrored after detection.
        points = [(int((1 - p.x) * width), int(p.y * height)) for p in landmarks]

        for bone in vision.HandLandmarksConnections.HAND_CONNECTIONS:
            cv2.line(frame, points[bone.start], points[bone.end], (0, 255, 0), 2)

        for i, (x, y) in enumerate(points):
            cv2.circle(frame, (x, y), 5, (0, 0, 255), -1)
            # Landmark numbers: 0 = wrist, 4/8/12/16/20 = fingertips.
            cv2.putText(
                frame,
                str(i),
                (x + 6, y - 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (255, 255, 255),
                1,
            )

        label = f"{handedness[0].category_name} {handedness[0].score:.2f}"
        wrist_x, wrist_y = points[0]
        cv2.putText(
            frame,
            label,
            (wrist_x - 30, wrist_y + 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 0),
            2,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--camera", type=int, default=0, help="camera index")
    parser.add_argument("--hands", type=int, default=2, help="max hands to detect")
    args = parser.parse_args()

    ensure_model()

    capture = cv2.VideoCapture(args.camera)
    if not capture.isOpened():
        raise SystemExit(
            f"Could not open camera {args.camera}. On macOS, allow your terminal "
            "in System Settings > Privacy & Security > Camera, then restart it."
        )

    start = previous = time.monotonic()
    last_timestamp = -1
    try:
        with create_landmarker(args.hands) as landmarker:
            while True:
                ok, frame = capture.read()
                if not ok:
                    print("No frame received from the camera, stopping.")
                    break
                # VIDEO mode requires strictly increasing timestamps.
                now = time.monotonic()
                last_timestamp = max(last_timestamp + 1, int((now - start) * 1000))
                result = detect(landmarker, frame, last_timestamp)

                # Mirror only after detecting: flipping first would make
                # MediaPipe report your left hand as right and vice versa.
                frame = cv2.flip(frame, 1)
                draw_hands(frame, result)

                fps = 1 / max(now - previous, 1e-6)
                previous = now
                cv2.putText(
                    frame,
                    f"{fps:.0f} FPS",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 255),
                    2,
                )

                cv2.imshow(WINDOW, frame)
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
    finally:
        capture.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
