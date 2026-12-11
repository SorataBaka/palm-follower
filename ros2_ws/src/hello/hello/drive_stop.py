"""
Drive the robot with the keyboard. It only moves while a key is held.

    w = forward, s = backward, a = turn left, d = turn right
    space (or any other key) = stop now, q = quit

Forward is blocked while the light sensors see a wall close ahead.
"""

import os
import select
import signal
import sys
import termios
import time
import tty

import rclpy
from geometry_msgs.msg import Twist
from raspimouse_msgs.msg import LightSensors
from rclpy.node import Node
from rclpy.signals import SignalHandlerOptions

SPEED = 0.1  # m/s
TURN_SPEED = 0.8  # rad/s
WALL_LIMIT = 500  # forward sensors added together, higher = closer
# A terminal only reports key presses, not releases, so "let go" means no press
# for this long. It must be longer than the pause before a held key repeats.
KEY_TIMEOUT = 0.6  # seconds

# key: (forward speed, turning speed)
KEYS = {
    "w": (SPEED, 0.0),
    "s": (-SPEED, 0.0),
    "a": (0.0, TURN_SPEED),
    "d": (0.0, -TURN_SPEED),
}


class KeyboardDriver(Node):
    def __init__(self):
        super().__init__("keyboard_driver")
        self.key = None
        self.key_time = 0.0
        self.wall_ahead = False
        # send speed commands
        self.cmd_pub = self.create_publisher(Twist, "cmd_vel", 10)
        # listen to the light sensors
        self.create_subscription(LightSensors, "light_sensors", self.on_sensors, 10)
        self.create_timer(0.05, self.on_timer)

    def on_sensors(self, msg):
        self.wall_ahead = msg.forward_r + msg.forward_l > WALL_LIMIT

    def on_timer(self):
        # Read everything typed since last time; only the newest key counts
        if select.select([sys.stdin], [], [], 0)[0]:
            typed = os.read(sys.stdin.fileno(), 1024).decode(errors="ignore").lower()
            if not typed or "q" in typed:
                raise KeyboardInterrupt
            self.key = typed[-1]
            self.key_time = time.monotonic()
        elif time.monotonic() - self.key_time > KEY_TIMEOUT:
            self.key = None

        forward, turn = KEYS.get(self.key, (0.0, 0.0))
        if forward > 0 and self.wall_ahead:
            forward = 0.0
        self.send(forward, turn)

    def send(self, forward, turn):
        cmd = Twist()
        cmd.linear.x = forward
        cmd.angular.z = turn
        self.cmd_pub.publish(cmd)


def stop_signal(signum, frame):
    raise KeyboardInterrupt


def main():
    if not sys.stdin.isatty():
        sys.exit(
            "Run this directly in a terminal (ros2 run), so it can read your keys."
        )

    # Handle Ctrl-C ourselves, so a final stop can still be sent before ROS closes
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    signal.signal(signal.SIGTERM, stop_signal)
    signal.signal(signal.SIGHUP, stop_signal)  # terminal window closed

    node = KeyboardDriver()
    old_settings = termios.tcgetattr(sys.stdin)
    print(__doc__)
    try:
        tty.setcbreak(sys.stdin)  # get keys straight away, without Enter
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.send(0.0, 0.0)
        time.sleep(0.2)  # give the stop message time to go out
        termios.tcsetattr(sys.stdin, termios.TCSADRAIN, old_settings)
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
