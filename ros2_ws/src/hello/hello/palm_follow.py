"""
The robot follows your open palm, using its own camera.

Hold an open palm, fingers up, in front of the robot. It turns to keep the palm in the
middle of the picture. Where your hand is when you open it becomes the neutral distance:
from there, moving it away drives forward and moving it closer drives backward.
Close your hand, or take it out of view, and the robot stops. Opening it again sets a
new neutral distance.

The lidar has priority: the robot never drives or turns towards something close to it,
whatever your hand does. The small map in the corner shows what the lidar sees.

    ros2 run hello palm_follow

In the window: r = make the current distance neutral, q = quit
"""

import argparse
import signal
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from raspimouse_msgs.msg import LightSensors
from rclpy.qos import QoSProfile
from rclpy.signals import SignalHandlerOptions
from rclpy.utilities import remove_ros_args

from hello.camera_view import NEWEST_ONLY, CameraViewer
from hello.drive_stop import WALL_LIMIT, stop_signal
from hello.lidar_guard import LidarGuard, add_arguments

# Reuse the hand detection from experiment 02
PROJECT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(PROJECT / "experiments" / "02_gesture_classifier"))
from hand_utils import Clock, detect_all, draw_hand, make_detector, put_text

WINDOW = "Palm follow (q to quit)"

# Turning: offset is -1 (palm at the left edge) .. 1 (right edge)
MAX_TURN = 1.6  # rad/s, with the palm at the very edge
TURN_CURVE = 1.3  # 1 = straight line, higher = gentler near the middle
CENTER_WITHIN = 0.05  # offsets smaller than this count as centred

# Driving: error is how far the palm is from neutral, 0.2 = 20% further away
DRIVE_GAIN = 0.3  # m/s per unit of error
MAX_FORWARD = 0.15  # m/s
MAX_BACKWARD = 0.15  # m/s, slower because nothing sees behind the robot
DISTANCE_WITHIN = 0.12  # errors smaller than this count as neutral

# How fast the speed itself may change, so it ramps instead of jumping
TURN_RAMP = 3.0  # rad/s per second
DRIVE_RAMP = 0.5  # m/s per second

START_FRAMES = 5  # open palms in a row before it starts following
LOST_FRAMES = 3  # frames in a row without one before it stops
FORGET_AFTER = 0.5  # seconds without a hand before it forgets the neutral distance
FRAME_TIMEOUT = 0.5  # seconds without a usable camera picture before it stops
MAX_DELAY = 0.4  # ignore pictures this many seconds later than usual
SEND_EVERY = 0.05  # seconds between commands to the robot
SMOOTHING = 0.5  # 1 = raw measurements, lower = steadier but slower


def measure(landmarks, frame):
    """Return (offset, size, is_open) of a hand."""
    h, w = frame.shape[:2]
    pts = np.array([[p.x * w, p.y * h] for p in landmarks])
    center_x = pts[[0, 5, 9, 13, 17], 0].mean()
    # Wrist to middle-finger base: looks smaller the further away the hand is
    size = np.linalg.norm(pts[9] - pts[0]) / h
    # Open = all four fingertips clearly further from the wrist than the middle joints
    reach = np.linalg.norm(pts - pts[0], axis=1)
    is_open = all(reach[tip] > 1.2 * reach[tip - 2] for tip in (8, 12, 16, 20))
    return 2 * center_x / w - 1, size, is_open


def limit(value, low, high):
    return max(low, min(high, value))


def turn_speed(offset):
    """Response curve: 0 at the edge of the centre zone, rising smoothly to MAX_TURN."""
    amount = limit((abs(offset) - CENTER_WITHIN) / (1 - CENTER_WITHIN), 0.0, 1.0)
    speed = MAX_TURN * amount**TURN_CURVE
    # Palm on the right -> turn right, which ROS counts as negative
    return -speed if offset > 0 else speed


def ramp(current, target, most):
    """Move from current towards target, by no more than most."""
    return current + limit(target - current, -most, most)


class PalmTracker:
    """Decides how to move from what the camera sees, one frame at a time."""

    def __init__(self):
        self.following = False
        self.target_size = None  # palm size at the neutral distance
        self.offset = self.size = None
        self.seen = self.missed = 0
        self.last_seen = 0.0

    def update(self, palm, now, closed=False):
        """
        palm is (offset, size), or None if there's no open palm in the picture.
        closed means a hand is there, but not open.
        """
        if palm is None:
            self.seen = 0
            self.missed += 1
            if self.missed >= LOST_FRAMES:
                self.stop()
                # Closing the hand is deliberate, so the next open palm starts fresh. If
                # the hand just vanished, detection may only have dropped out briefly.
                if closed:
                    self.target_size = None
            if now - self.last_seen > FORGET_AFTER:
                self.stop()  # it can't follow without a neutral distance
                self.target_size = None
            return self.command()

        self.seen += 1
        self.missed = 0
        self.last_seen = now
        if self.offset is None:
            self.offset, self.size = palm
        else:
            self.offset += SMOOTHING * (palm[0] - self.offset)
            self.size += SMOOTHING * (palm[1] - self.size)
        if self.seen >= START_FRAMES and not self.following:
            self.following = True
            if self.target_size is None:
                self.target_size = self.size
        return self.command()

    def stop(self):
        self.following = False
        self.seen = 0
        self.offset = self.size = None

    def distance_error(self):
        # Twice as far away looks half as big
        return self.target_size / self.size - 1

    def command(self):
        """Return (forward m/s, turn rad/s)."""
        if not self.following:
            return 0.0, 0.0
        forward = 0.0
        turn = turn_speed(self.offset)
        error = self.distance_error()
        if abs(error) > DISTANCE_WITHIN:
            forward = limit(DRIVE_GAIN * error, -MAX_BACKWARD, MAX_FORWARD)
        return forward, turn


class PalmFollower(CameraViewer):
    def __init__(self, topic=None, lidar_yaw=0.0, use_lidar=True):
        super().__init__(topic, "palm_follower")
        self.guard = LidarGuard(self, lidar_yaw, use_lidar)
        self.wall_ahead = False
        # Depth 1: if the network stalls, only the newest command is sent afterwards
        self.cmd_pub = self.create_publisher(Twist, "cmd_vel", QoSProfile(depth=1))
        self.create_subscription(
            LightSensors, "light_sensors", self.on_sensors, NEWEST_ONLY
        )

    def on_sensors(self, msg):
        self.wall_ahead = msg.forward_r + msg.forward_l > WALL_LIMIT

    def send(self, forward, turn):
        if forward > 0 and self.wall_ahead:
            forward = 0.0
        cmd = Twist()
        cmd.linear.x = float(forward)
        cmd.angular.z = float(turn)
        self.cmd_pub.publish(cmd)


def describe(node, tracker, forward, turn):
    if not tracker.following:
        return "STOP - show an open palm", (0, 0, 255)
    parts = []
    if forward > 0:
        parts.append("wall ahead" if node.wall_ahead else "forward")
    elif forward < 0:
        parts.append("backward")
    if turn:
        parts.append("left" if turn > 0 else "right")
    return "following: " + (" + ".join(parts) or "holding position"), (0, 255, 0)


def print_summary(log):
    """log has (delay, frame interval) in seconds for every picture."""
    if len(log) < 2:
        return
    delay, gap = np.array(log).T * 1000
    print(f"Video: {len(log)} pictures, {1000 / gap.mean():.0f} per second")
    print(
        f"  extra delay: usually {np.median(delay):.0f} ms, worst {delay.max():.0f} ms"
    )
    print(f"  longest gap between pictures: {gap.max():.0f} ms")
    print(f"  ignored for being too late: {(delay > MAX_DELAY * 1000).mean():.0%}")


def follow(node, detector, log):
    tracker = PalmTracker()
    clock = Clock()
    last_frame_time = 0.0
    last_usable = 0.0  # when the last picture arrived that wasn't too late
    last_sent = 0.0
    landmarks = None
    command = (0.0, 0.0)  # what the tracker wants
    speed = (0.0, 0.0)  # what the robot is told, ramping towards command

    while True:
        now = time.monotonic()
        new_frame = node.frame is not None and node.frame_time != last_frame_time
        if new_frame:
            if last_frame_time:
                log.append((node.delay, node.frame_time - last_frame_time))
            last_frame_time, frame = node.frame_time, node.frame
        if new_frame and node.delay <= MAX_DELAY:
            last_usable = now
            result = detect_all(detector, clock, frame)
            landmarks = palm = None
            if result.hand_landmarks:
                landmarks = result.hand_landmarks[0]
                offset, size, is_open = measure(landmarks, frame)
                if is_open:
                    palm = (offset, size)
            closed = landmarks is not None and palm is None
            command = tracker.update(palm, now, closed)
        elif now - last_usable > FRAME_TIMEOUT:
            # Never keep driving on an old picture
            tracker.stop()
            landmarks, command = None, (0.0, 0.0)

        if now - last_sent >= SEND_EVERY:
            if tracker.following:
                step = min(now - last_sent, 0.1)
                speed = (
                    ramp(speed[0], command[0], DRIVE_RAMP * step),
                    ramp(speed[1], command[1], TURN_RAMP * step),
                )
            else:
                speed = (0.0, 0.0)  # stopping is never ramped
            speed = node.guard.limit(*speed)  # the lidar always has the last word
            node.send(*speed)
            last_sent = now

        view = node.picture()
        if landmarks is not None:
            draw_hand(view, landmarks)
        text, color = describe(node, tracker, *command)
        put_text(view, text, 60, color)
        if tracker.following:
            put_text(
                view,
                f"distance: {1 + tracker.distance_error():.0%} of neutral",
                90,
                (255, 255, 255),
            )
        if node.guard.status():
            put_text(view, node.guard.status(), 120, (0, 0, 255))
        node.guard.draw(view)
        cv2.imshow(WINDOW, view)
        key = cv2.waitKey(5) & 0xFF
        if key == ord("q"):
            return
        if key == ord("r") and tracker.following:
            tracker.target_size = tracker.size


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--topic", help="camera topic (default: find it automatically)")
    add_arguments(parser)
    args = parser.parse_args(remove_ros_args()[1:])

    # Handle Ctrl-C ourselves, so a final stop can still be sent before ROS closes
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    signal.signal(signal.SIGTERM, stop_signal)
    signal.signal(signal.SIGHUP, stop_signal)  # terminal window closed
    node = PalmFollower(args.topic, args.lidar_yaw, not args.no_lidar)
    # Receive pictures and sensor readings in the background while we detect and draw
    executor = rclpy.executors.SingleThreadedExecutor()
    executor.add_node(node)
    spinner = threading.Thread(target=executor.spin, daemon=True)
    spinner.start()
    log = []
    try:
        with make_detector() as detector:
            follow(node, detector, log)
    except KeyboardInterrupt:
        pass
    finally:
        node.send(0.0, 0.0)
        time.sleep(0.2)  # give the stop message time to go out
        cv2.destroyAllWindows()
        executor.shutdown()
        spinner.join(timeout=2)
        node.destroy_node()
        rclpy.shutdown()
        print_summary(log)


if __name__ == "__main__":
    main()
