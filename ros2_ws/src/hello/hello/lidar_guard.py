"""
Keeps the robot from driving or turning into things the lidar sees.

It has priority over every other command: something on the left blocks turning left,
something behind blocks driving backward, and so on. Each movement slows down as the
space runs out, then stops. Without fresh lidar data nothing is allowed to move.

Turning on the spot swings every corner round in a circle, so the back corner sweeps
into things on the other side too: anything inside that circle blocks turning either way.
"""

import math
import time

import cv2
import numpy as np
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import LaserScan

# Size of the robot, measured from the lidar at its centre, in metres
HALF_LENGTH = 0.07
HALF_WIDTH = 0.06
RADIUS = 0.09           # centre to corner
SIDE_MARGIN = 0.03      # extra width kept free when driving

# Free space in metres: below the first number the movement is blocked, and between
# the two it gets slower
DRIVE_SPACE = (0.15, 0.40)
TURN_SPACE = (0.10, 0.25)
SWEEP_MARGIN = 0.03     # free space kept around the turning circle, in any direction

SCAN_TIMEOUT = 0.5      # seconds without a scan before everything is blocked
NEWEST_ONLY = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
SIDES = ("front", "back", "left", "right")
# "around" is the free space outside the turning circle, in any direction
CLEAR = {side: math.inf for side in (*SIDES, "around")}


def add_arguments(parser):
    parser.add_argument("--lidar-yaw", type=float, default=0.0, metavar="DEGREES",
                        help="which way the lidar's front points on the robot: "
                             "0 = forward, 90 = left, 180 = backward")
    parser.add_argument("--no-lidar", action="store_true",
                        help="drive without the lidar: nothing will block movement")


def allowed(space, limits):
    """How much of a movement is allowed, 0 (blocked) .. 1 (free)."""
    stop, slow = limits
    return max(0.0, min(1.0, (space - stop) / (slow - stop)))


def nearest(distances):
    """Second-smallest distance, so one stray reading can't block the robot."""
    return float(np.partition(distances, 1)[1]) if len(distances) > 1 else math.inf


class LidarGuard:
    def __init__(self, node, yaw_degrees=0.0, enabled=True):
        self.node = node
        self.yaw = math.radians(yaw_degrees)
        self.enabled = enabled
        self.space = dict(CLEAR)     # free space in each direction
        self.points = np.empty((0, 2))
        self.scan_time = None
        self.sub = None
        if enabled:
            self.timer = node.create_timer(0.5, self.find_lidar)

    def find_lidar(self):
        if self.sub is not None:
            return
        for name, types in self.node.get_topic_names_and_types():
            if "sensor_msgs/msg/LaserScan" in types and self.node.count_publishers(name):
                self.sub = self.node.create_subscription(
                    LaserScan, name, self.on_scan, NEWEST_ONLY)
                self.node.get_logger().info(f"Lidar found on {name}")
                return

    def on_scan(self, msg):
        r = np.array(msg.ranges, dtype=float)
        angle = msg.angle_min + np.arange(len(r)) * msg.angle_increment + self.yaw
        if self.scan_time is None and len(r) * abs(msg.angle_increment) < math.radians(350):
            self.node.get_logger().warning(
                "This lidar doesn't see all the way around, so it can't protect every side")
        # Lidars report "nothing there" as 0, inf or nan
        ok = np.isfinite(r) & (r > 0) & (r >= msg.range_min) & (r <= msg.range_max)
        if not ok.any():
            return  # covered or faulty: let it time out, which blocks everything
        # ROS directions: x = forward, y = left
        r, angle = r[ok], angle[ok]
        points = np.column_stack([r * np.cos(angle), r * np.sin(angle)])
        # Leave out the robot itself
        x, y = points.T
        points = points[(abs(x) > HALF_LENGTH) | (abs(y) > HALF_WIDTH)]
        self.space = self.measure(points)
        self.points = points
        self.scan_time = time.monotonic()

    @staticmethod
    def measure(points):
        x, y = points.T
        in_path = abs(y) < HALF_WIDTH + SIDE_MARGIN
        # The sides reach 60 degrees either way, to include the corners
        beside = abs(x) < abs(y) * math.tan(math.radians(60))
        reach = np.hypot(x, y) - RADIUS
        return {
            "front": nearest(x[in_path & (x > 0)]) - HALF_LENGTH,
            "back": nearest(-x[in_path & (x < 0)]) - HALF_LENGTH,
            "left": nearest(reach[beside & (y > 0)]),
            "right": nearest(reach[beside & (y < 0)]),
            "around": nearest(reach),
        }

    def ready(self):
        if not self.enabled:
            return True
        return self.scan_time is not None and time.monotonic() - self.scan_time < SCAN_TIMEOUT

    def blocked(self):
        """Names of the blocked sides."""
        if not self.enabled:
            return []
        if not self.ready():
            return list(SIDES)
        sweep_blocked = self.space["around"] < SWEEP_MARGIN
        return [side for side in SIDES
                if not allowed(self.space[side],
                               DRIVE_SPACE if side in ("front", "back") else TURN_SPACE)
                or (sweep_blocked and side in ("left", "right"))]

    def limit(self, forward, turn):
        """Return (forward, turn) with everything unsafe taken out."""
        if not self.enabled:
            return forward, turn
        if not self.ready():
            return 0.0, 0.0
        space = self.space
        forward *= allowed(space["front" if forward > 0 else "back"], DRIVE_SPACE)
        turn *= allowed(space["left" if turn > 0 else "right"], TURN_SPACE)  # left = positive
        if space["around"] < SWEEP_MARGIN:
            turn = 0.0
        return forward, turn

    def status(self):
        """Short text for the screen, or None if there's nothing to report."""
        if not self.enabled:
            return "lidar off"
        if self.sub is None:
            return "BLOCKED - no lidar found"
        if not self.ready():
            return "BLOCKED - lidar stopped sending"
        blocked = self.blocked()
        return "lidar blocks: " + ", ".join(blocked) if blocked else None

    def draw(self, frame, size=140, view=1.0):
        """Draw a small map in the bottom right corner. Up = forward, view in metres."""
        if not self.enabled:
            return
        h, w = frame.shape[:2]
        size = min(size, h // 2, w // 2)
        area = frame[h - size:, w - size:]
        area[:] = area // 4
        c, scale = size // 2, size / 2 / view
        if self.ready():
            # Read it once: new scans replace self.points from another thread
            points = self.points
            for x, y in points[np.abs(points).max(axis=1) < view]:
                cv2.circle(area, (int(c - y * scale), int(c - x * scale)), 1, (0, 255, 255), -1)
        blocked = self.blocked()
        e = size - 2
        sides = {"front": ((1, 1), (e, 1)), "back": ((1, e), (e, e)),
                 "left": ((1, 1), (1, e)), "right": ((e, 1), (e, e))}
        for side, (a, b) in sides.items():
            cv2.line(area, a, b, (0, 0, 255) if side in blocked else (0, 160, 0), 3)
        cv2.arrowedLine(area, (c, c + 6), (c, c - 8), (255, 255, 255), 2, tipLength=0.5)
