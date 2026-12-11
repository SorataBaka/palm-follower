# media_robotics

Controlling a Raspberry Pi Mouse with hand gestures. For now, everything runs
locally on a webcam. Run all commands from this folder.

## Experiments

### 01: hand landmarks

Draws MediaPipe's 21 hand landmarks on the webcam feed.

    uv run experiments/01_hand_landmarks.py

### 02: gesture classifier

Trains a small neural network on your own gestures, then recognises them live.

    uv run experiments/02_gesture_classifier/collect.py   # 1. record samples
    uv run experiments/02_gesture_classifier/train.py     # 2. train the model
    uv run experiments/02_gesture_classifier/run.py       # 3. recognise live

While `open_palm` is confirmed, `run.py` also shows how far the palm tilts left or
right, in degrees.

Edit `GESTURES` in `hand_utils.py` to change the gestures, and record samples for
at least two of them before training.

### 03: gesture drive

Drives the robot with an open palm: facing the camera moves it straight forward, and
rotating your wrist steers it that way while it moves, sharpest at about 45 degrees.
Pointing (index finger up) drives backward, and anything else stops it. Press `c` with
your palm facing forward to set straight ahead. Start the ROS node first, then the
camera script in a second terminal:

    ros2 run hello gesture_drive                  # inside `pixi shell`
    uv run experiments/03_gesture_drive/drive.py

`TURN_SPEED` in `ros2_ws/src/hello/hello/gesture_drive.py` sets how sharply it steers,
and `SPEED` in `drive_stop.py` how fast it drives.

## ROS 2

ROS 2 Humble runs in its own pixi environment (Python 3.14), separate from the
`uv` one used by the experiments (Python 3.12).

    pixi shell        # activate ROS 2; type `exit` to leave
    pixi run build    # build the packages in ros2_ws/src

Use `pixi run build` instead of plain `colcon build`, which can't find Python when
building `raspimouse_msgs`. Run `pixi shell` again after the first build, or after
adding a package, to load it.

Then, inside `pixi shell`:

    ros2 run hello hello_test    # drive with W/A/S/D, space = stop, q = quit
    ros2 run hello camera_view   # show the robot's camera (the robot must publish it)
    ros2 run hello palm_follow   # follow your open palm, using the robot's camera

Run only one of `hello_test`, `gesture_drive` and `palm_follow` at a time, since they all
drive the robot. In `palm_follow`, the distance where you open your hand is neutral:
move it away to drive forward, closer to drive back, and close it to stop. Its speeds are at the top of `palm_follow.py`.

- `ros2_ws/src/hello`: our own nodes
- `ros2_ws/src/raspimouse_msgs`: Raspberry Pi Mouse message types

## On the robot

`robot/start.sh` runs on the Raspberry Pi. It starts the robot, camera and lidar, then
turns the motors on. Ctrl-C turns the motors off and stops everything.

    ./start.sh ld19     # or rplidar_a1, ld06, lds01, urg, none
