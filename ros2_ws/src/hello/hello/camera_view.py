"""
Show the robot's camera in a window. Press q in the window to quit.

    ros2 run hello camera_view                             # find the camera topic itself
    ros2 run hello camera_view --topic /image_raw          # or choose one

Something on the robot has to publish the camera first. Compressed (JPEG) topics are
preferred, because raw video is usually too much data for Wi-Fi.
"""

import argparse
import time
from collections import deque

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from rclpy.utilities import remove_ros_args
from sensor_msgs.msg import CompressedImage, Image

WINDOW = "Robot camera (q to quit)"
NO_SIGNAL_AFTER = 1.0  # seconds without a frame before warning on screen
# Keep only the newest message and never ask for lost ones again, so that a slow
# network costs us some pictures instead of building up a queue of old ones
NEWEST_ONLY = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
# Best first
TYPES = {
    "sensor_msgs/msg/CompressedImage": CompressedImage,
    "sensor_msgs/msg/Image": Image,
}


class CameraViewer(Node):
    def __init__(self, topic=None, name="camera_viewer"):
        super().__init__(name)
        self.wanted = topic
        self.sub = None
        self.bridge = CvBridge()
        self.frame = None
        self.frame_time = 0.0
        self.arrivals = deque()  # (time, bytes) of each frame in the last second
        self.delays = deque()    # (time, raw delay) of each frame in the last minute
        self.delay = 0.0         # how late the newest frame is, in seconds
        self.get_logger().info(f"Looking for {topic or 'a camera topic'}...")
        self.create_timer(0.5, self.find_camera)

    def find_camera(self):
        """Topics take a moment to show up, so keep looking until one does."""
        if self.sub is not None:
            return
        found = []
        for name, types in self.get_topic_names_and_types():
            if self.wanted and name != self.wanted:
                continue
            # Depth images use the same message type but aren't normal pictures
            if name.endswith("/compressedDepth") or not self.count_publishers(name):
                continue
            found += [(list(TYPES).index(t), name, t) for t in types if t in TYPES]
        if not found:
            return
        _, name, type_name = min(found)
        self.sub = self.create_subscription(
            TYPES[type_name], name, self.on_image, NEWEST_ONLY)
        self.get_logger().info(f"Showing {name} ({type_name})")

    def on_image(self, msg):
        if isinstance(msg, CompressedImage):
            frame = cv2.imdecode(np.frombuffer(msg.data, np.uint8), cv2.IMREAD_COLOR)
        else:
            frame = self.bridge.imgmsg_to_cv2(msg, "bgr8")
        if frame is None:
            self.get_logger().warning("Got a frame that could not be decoded", once=True)
            return
        now = time.monotonic()
        self.measure_delay(msg.header.stamp, now)
        self.arrivals.append((now, len(msg.data)))
        self.frame, self.frame_time = frame, now

    def measure_delay(self, stamp, now):
        """
        Work out how much later than usual this frame is.

        The robot's clock differs from ours, so the true delay can't be known. Instead,
        compare with the fastest frame of the last minute.
        """
        self.delays.append((now, time.time() - (stamp.sec + stamp.nanosec / 1e9)))
        while now - self.delays[0][0] > 60:
            self.delays.popleft()
        self.delay = self.delays[-1][1] - min(d for _, d in self.delays)

    def picture(self):
        """The newest frame with its status drawn on it."""
        if self.frame is None:
            view = np.zeros((480, 640, 3), np.uint8)
            text, color = "Waiting for the camera...", (255, 255, 255)
        else:
            view = self.frame.copy()
            now = time.monotonic()
            while self.arrivals and now - self.arrivals[0][0] > 1:
                self.arrivals.popleft()
            age = now - self.frame_time
            if age > NO_SIGNAL_AFTER:
                # An old picture looks just like a live one, so make it obvious
                text, color = f"NO SIGNAL for {age:.0f}s", (0, 0, 255)
            else:
                mbits = sum(size for _, size in list(self.arrivals)) * 8 / 1e6
                text = (f"{len(self.arrivals)} FPS  {mbits:.1f} Mbit/s  "
                        f"+{self.delay * 1000:.0f} ms")
                color = (0, 255, 255)
        cv2.putText(view, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        return view


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--topic", help="camera topic (default: find it automatically)")
    args = parser.parse_args(remove_ros_args()[1:])

    rclpy.init()
    node = CameraViewer(args.topic)
    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.02)
            cv2.imshow(WINDOW, node.picture())
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        cv2.destroyAllWindows()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
