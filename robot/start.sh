#!/bin/bash
# Starts everything that has to run on the Raspberry Pi: robot, camera, lidar, motors.
# Press Ctrl-C to turn the motors off and stop it all.
#
#   ./start.sh LIDAR     LIDAR is one of: rplidar_a1, ld19, ld06, lds01, urg, none

# Started with `sh start.sh`? Switch to bash, which this script needs
[ -n "$BASH_VERSION" ] || exec bash "$0" "$@"

export ROS_DOMAIN_ID=4
export ROS_LOCALHOST_ONLY=0
LOG_DIR="$HOME/robot_logs"

case "$1" in
    rplidar_a1) LIDAR_CMD="ros2 launch sllidar_ros2 sllidar_a1_launch.py" ;;
    ld19)       LIDAR_CMD="ros2 launch ldlidar_stl_ros2 ld19.launch.py" ;;
    ld06)       LIDAR_CMD="ros2 launch ldlidar_stl_ros2 ld06.launch.py" ;;
    lds01)      LIDAR_CMD="ros2 launch hls_lfcd_lds_driver hlds_laser.launch.py" ;;
    urg)        LIDAR_CMD="ros2 run urg_node urg_node_driver --ros-args -p serial_port:=/dev/ttyACM0" ;;
    none)       LIDAR_CMD="" ;;
    *)          echo "Usage: $0 rplidar_a1|ld19|ld06|lds01|urg|none"; exit 1 ;;
esac

source /opt/ros/humble/setup.bash || exit 1
if [ -f "$HOME/ros2_ws/install/setup.bash" ]; then
    source "$HOME/ros2_ws/install/setup.bash"
fi

if pgrep -f "raspimouse.launch|v4l2_camera_node" > /dev/null; then
    echo "The robot or camera is already running. Stop it first, then try again."
    exit 1
fi

mkdir -p "$LOG_DIR"
NAMES=()
PIDS=()

# Give each program its own process group, so Ctrl-C reaches only this script and the
# motors can be turned off before the robot node stops
set -m

start() {  # start NAME COMMAND...
    local name=$1
    shift
    echo "Starting $name"
    "$@" > "$LOG_DIR/$name.log" 2>&1 < /dev/null &
    NAMES+=("$name")
    PIDS+=($!)
}

motors() {  # motors true|false
    timeout 10 ros2 service call /motor_power std_srvs/srv/SetBool "{data: $1}" 2>&1 |
        grep -q "success=True"
}

stop_all() {
    trap '' INT TERM HUP  # don't interrupt the shutdown itself
    echo
    echo "Turning the motors off"
    motors false || echo "WARNING: could not confirm the motors are off. Use the switch on the robot."
    for pid in "${PIDS[@]}"; do kill -INT -- "-$pid" 2> /dev/null; done
    sleep 3
    for pid in "${PIDS[@]}"; do kill -KILL -- "-$pid" 2> /dev/null; done
    echo "Stopped"
    exit
}
trap stop_all INT TERM HUP

start robot ros2 launch raspimouse raspimouse.launch.py
start camera ros2 run v4l2_camera v4l2_camera_node --ros-args -p "image_size:=[320,240]"
if [ -n "$LIDAR_CMD" ]; then
    start lidar $LIDAR_CMD
fi

echo "Waiting for the robot"
for _ in {1..30}; do
    ros2 service list 2> /dev/null | grep -qx "/motor_power" && break
    sleep 1
done

if motors true; then
    echo "Motors are ON. Press Ctrl-C to stop everything."
else
    echo "WARNING: could not turn the motors on. See $LOG_DIR/robot.log"
fi

# Say so if one of the programs stops
while true; do
    for i in "${!PIDS[@]}"; do
        if [ -n "${PIDS[$i]}" ] && ! kill -0 "${PIDS[$i]}" 2> /dev/null; then
            echo "WARNING: ${NAMES[$i]} stopped. Last lines of $LOG_DIR/${NAMES[$i]}.log:"
            tail -n 5 "$LOG_DIR/${NAMES[$i]}.log"
            unset "PIDS[$i]"
        fi
    done
    sleep 2
done
