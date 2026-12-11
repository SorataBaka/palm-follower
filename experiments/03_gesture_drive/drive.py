"""
Experiment 03: drive the robot with your hand.

    open palm facing the camera = drive forward
    open palm turned sideways   = keep driving and steer that way, harder the further you
                                  rotate your wrist (sharpest at about 45 degrees)
    point (index finger up)     = drive backward
    anything else               = stop (fist, other gestures, no hand)

A palm facing the camera doesn't read as exactly 0. The starting value suits a right
hand; hold your open palm facing forward and press c to set it for yours.
This script only sends commands to the ROS node, so start that first, in pixi shell:
    ros2 run hello gesture_drive
Without it, this script still runs and shows what it would send.
Press q in the video window to quit.

Add --debug to show the model's raw guess and save every frame to debug_log.csv.
"""

import argparse
import csv
import json
import socket
import sys
import time
from pathlib import Path

import cv2
import joblib

# Reuse the gesture recognition from experiment 02
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "02_gesture_classifier"))
from hand_utils import (Clock, detect_all, draw_hand, make_detector, palm_facing, palm_tilt,
                        put_text, to_features)
from run import MIN_CONFIDENCE, MODEL_PATH, GestureFilter

ROBOT_NODE = ("127.0.0.1", 5005)  # must match PORT in gesture_drive.py
LOG_PATH = Path(__file__).resolve().parent / "debug_log.csv"
# Chosen because an open palm or fist is almost never misread as it, unlike ok and peace
BACKWARD_GESTURE = "point"
# Measured from a recording: a real 45 degree turn reads as roughly 30 to 40.
NEUTRAL = -13.0                   # reading with a right palm facing the camera
STRAIGHT_WITHIN = 12              # degrees either side of neutral that count as straight
MAX_ANGLE = 30                    # degrees from neutral; turning further isn't sharper
SMOOTHING = 0.3                   # 1 = raw angle, lower = steadier but slower


def smooth(angle, new):
    if angle is None:
        return new
    # A palm turned past side-on flips between +90 and -90. A real hand can't jump from
    # one far side to the other in one frame, so stay on the side it was on.
    if abs(angle) > 30 and abs(new) > 60 and (angle > 0) != (new > 0):
        new = 90.0 if angle > 0 else -90.0
    return angle + SMOOTHING * (new - angle)


def drive_command(angle):
    """
    Turn a palm angle in degrees into (forward, turn): forward is 0 or 1, and turn
    goes from -1 (full right) to 1 (full left).
    """
    # Starts from 0 at the edge of the straight zone, so the steering never jumps
    turn = (abs(angle) - STRAIGHT_WITHIN) / (MAX_ANGLE - STRAIGHT_WITHIN)
    turn = min(max(turn, 0.0), 1.0)
    return 1.0, -turn if angle > 0 else turn  # ROS counts left turns as positive


def describe(forward, turn):
    if not forward:
        return "STOP"
    text = "forward" if forward > 0 else "backward"
    if turn:
        text += f" + {'left' if turn > 0 else 'right'} {abs(turn):.0%}"
    return text


def save_log(rows):
    """One row per frame. Landmarks are included so a session can be replayed."""
    names = ["time", "detected_hand", "best", "confidence", "confirmed", "facing",
             "tilt", "neutral", "forward", "turn", "width", "height"]
    names += [f"{axis}{i}" for i in range(21) for axis in "xyz"]
    names += [f"world_{axis}{i}" for i in range(21) for axis in "xyz"]
    with open(LOG_PATH, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(names)
        writer.writerows(rows)
    print(f"Saved {len(rows)} frames to {LOG_PATH}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--debug", action="store_true",
                        help="show the raw guess and save every frame to debug_log.csv")
    debug = parser.parse_args().debug
    log = []

    model = joblib.load(MODEL_PATH)
    gesture_filter = GestureFilter()
    angle = None   # smoothed palm angle, only while open_palm is confirmed
    neutral = NEUTRAL  # palm angle that counts as straight ahead, set with c
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    def send(forward, turn):
        sock.sendto(json.dumps({"forward": forward, "turn": turn}).encode(), ROBOT_NODE)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Could not open the webcam.")
        return

    clock = Clock()
    try:
        with make_detector() as detector:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                frame = cv2.flip(frame, 1)

                result = detect_all(detector, clock, frame)
                landmarks = world = handedness = None
                guess, best, conf, facing = None, None, 0.0, None
                if result.hand_landmarks:
                    landmarks = result.hand_landmarks[0]
                    world = result.hand_world_landmarks[0]
                    handedness = result.handedness[0][0].category_name
                    draw_hand(frame, landmarks)
                    probs = model.predict_proba([to_features(landmarks, handedness)])[0]
                    best, conf = model.classes_[probs.argmax()], probs.max()
                    if conf >= MIN_CONFIDENCE:
                        guess = best
                    facing = palm_facing(landmarks, frame)
                confirmed = gesture_filter.update(guess)

                if confirmed != "open_palm":
                    angle = None
                elif guess == "open_palm":  # skip glitch frames and keep the last angle
                    angle = smooth(angle, facing)

                if confirmed == BACKWARD_GESTURE:
                    forward, turn = -1.0, 0.0
                elif angle is not None:
                    forward, turn = drive_command(angle - neutral)
                else:
                    forward, turn = 0.0, 0.0
                send(forward, turn)

                put_text(frame, f"gesture: {confirmed or '-'}", 30)
                put_text(frame, describe(forward, turn), 60,
                         (0, 255, 0) if forward else (0, 0, 255))
                if angle is not None:
                    put_text(frame, f"facing: {angle - neutral:+.0f} deg (c = set as straight)",
                             90, (255, 255, 255))

                if debug:
                    raw = "no hand" if best is None else (
                        f"{best} {conf:.2f}, {facing:+.0f} deg")
                    put_text(frame, f"raw: {raw}", 120, (255, 255, 0))
                    tilt, points = None, []
                    if landmarks is not None:
                        tilt = palm_tilt(landmarks, frame)
                        points = [round(v, 5) for p in [*landmarks, *world]
                                  for v in (p.x, p.y, p.z)]
                    log.append([round(time.monotonic(), 3), handedness, best, round(conf, 3),
                                confirmed, facing, tilt, neutral, forward, turn,
                                frame.shape[1], frame.shape[0], *points])

                cv2.imshow("Gesture drive (q to quit)", frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key == ord("c") and angle is not None:
                    neutral = angle
                    print(f"Straight ahead is now {neutral:+.0f} deg")
    except KeyboardInterrupt:
        pass
    finally:
        send(0.0, 0.0)
        cap.release()
        cv2.destroyAllWindows()
        if debug:
            save_log(log)


if __name__ == "__main__":
    main()
