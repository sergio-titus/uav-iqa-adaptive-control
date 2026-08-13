#!/usr/bin/env bash
set -e

source /opt/ros/humble/setup.bash

VENV_PATH="${UAV_VENV:-$HOME/venvs/uav_lar_iqa}"

if [ -f "$VENV_PATH/bin/activate" ]; then
    source "$VENV_PATH/bin/activate"
fi

cd "$(dirname "$0")/.."

export PYTHONPATH="$PWD:$PWD/iqa:$PYTHONPATH"

python3 iqa/lar_iqa_ros_node.py
