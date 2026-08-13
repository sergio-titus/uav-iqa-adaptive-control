#!/usr/bin/env bash
set -e

python3 -m venv ~/venvs/uav_lar_iqa
source ~/venvs/uav_lar_iqa/bin/activate

python -m pip install --upgrade pip setuptools wheel

pip install -r requirements.txt

echo
echo "Python environment ready."
echo "Remember to source ROS 2 Humble separately:"
echo "source /opt/ros/humble/setup.bash"
