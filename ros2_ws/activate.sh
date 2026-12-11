# Run by pixi when the environment is activated (see pixi.toml).
if [ -f "$PIXI_PROJECT_ROOT/ros2_ws/install/local_setup.sh" ]; then
    COLCON_CURRENT_PREFIX="$PIXI_PROJECT_ROOT/ros2_ws/install"
    . "$COLCON_CURRENT_PREFIX/local_setup.sh"
    unset COLCON_CURRENT_PREFIX

    # ROS finds message libraries through DYLD_LIBRARY_PATH, but macOS drops that
    # variable when pixi starts a shell. Link them into the environment's lib
    # folder instead, which is always searched.
    find "$PIXI_PROJECT_ROOT/ros2_ws/install" -path '*/lib/*.dylib' -maxdepth 3 \
        -exec ln -sf {} "$CONDA_PREFIX/lib/" \;
fi

# RoboStack puts this environment's own Python 3.14 packages on PYTHONPATH. Its
# Python finds them anyway, but `uv run` (Python 3.12) would pick them up and
# crash, so take them out.
PYTHONPATH="$(printf '%s' "$PYTHONPATH" | tr ':' '\n' | grep -v "^$CONDA_PREFIX/" | paste -sd: -)"
export PYTHONPATH
