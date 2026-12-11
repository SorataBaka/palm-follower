"""
Passes drive commands from experiments/03_gesture_drive/drive.py to the robot.

The camera script runs in the uv environment, without ROS, so it sends its commands
here over a local socket. The robot is stopped if they stop
arriving, and forward is blocked while the light sensors see a wall close ahead.
The lidar has priority: the robot never drives or turns towards something close to it.
"""

import argparse
import json
import math
import signal
import socket
import time

import rclpy
from geometry_msgs.msg import Twist
from raspimouse_msgs.msg import LightSensors
from rclpy.node import Node
from rclpy.signals import SignalHandlerOptions
from rclpy.utilities import remove_ros_args

from hello.drive_stop import SPEED, WALL_LIMIT, stop_signal
from hello.lidar_guard import LidarGuard, add_arguments

PORT = 5005             # must match ROBOT_NODE in drive.py
TURN_SPEED = 2.5        # rad/s at full steering (the keyboard has its own, slower one)
COMMAND_TIMEOUT = 0.3   # seconds without a command before stopping


def clamp(value, low, high):
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("not a usable number")
    return max(low, min(high, value))


class GestureDriver(Node):
    def __init__(self, lidar_yaw=0.0, use_lidar=True):
        super().__init__("gesture_driver")
        self.guard = LidarGuard(self, lidar_yaw, use_lidar)
        self.lidar_status = None
        self.command = (0.0, 0.0)  # forward -1 (back)..1, turn -1 (right)..1 (left)
        self.command_time = None   # None = no camera script connected
        self.wall_ahead = False

        # Only this computer can send commands
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(("127.0.0.1", PORT))
        self.sock.setblocking(False)

        self.cmd_pub = self.create_publisher(Twist, "cmd_vel", 10)
        self.create_subscription(LightSensors, "light_sensors", self.on_sensors, 10)
        self.create_timer(0.05, self.on_timer)
        self.get_logger().info("Waiting for drive.py")

    def on_sensors(self, msg):
        self.wall_ahead = msg.forward_r + msg.forward_l > WALL_LIMIT

    def read_commands(self):
        """Read everything that arrived; only the newest command counts."""
        while True:
            try:
                data = json.loads(self.sock.recv(1024))
                command = (clamp(data["forward"], -1, 1), clamp(data["turn"], -1, 1))
            except BlockingIOError:
                return
            except (ValueError, KeyError, TypeError):
                continue  # not a valid command
            if self.command_time is None:
                self.get_logger().info("Receiving commands")
            self.command = command
            self.command_time = time.monotonic()

    def on_timer(self):
        self.read_commands()
        if (self.command_time is not None
                and time.monotonic() - self.command_time > COMMAND_TIMEOUT):
            self.get_logger().warning("Commands stopped arriving, stopping the robot")
            self.command = (0.0, 0.0)
            self.command_time = None

        forward, turn = self.command
        if forward > 0 and self.wall_ahead:
            forward = 0.0
        # The lidar always has the last word
        self.send(*self.guard.limit(forward * SPEED, turn * TURN_SPEED))
        if self.guard.status() != self.lidar_status:
            self.lidar_status = self.guard.status()
            self.get_logger().info(self.lidar_status or "lidar: all clear")

    def send(self, forward, turn):
        cmd = Twist()
        cmd.linear.x = float(forward)
        cmd.angular.z = float(turn)
        self.cmd_pub.publish(cmd)


def main():
    parser = argparse.ArgumentParser()
    add_arguments(parser)
    args = parser.parse_args(remove_ros_args()[1:])

    # Handle Ctrl-C ourselves, so a final stop can still be sent before ROS closes
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    signal.signal(signal.SIGTERM, stop_signal)
    signal.signal(signal.SIGHUP, stop_signal)  # terminal window closed

    node = GestureDriver(args.lidar_yaw, not args.no_lidar)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.send(0.0, 0.0)
        time.sleep(0.2)  # give the stop message time to go out
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
