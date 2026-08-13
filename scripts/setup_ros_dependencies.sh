#!/usr/bin/env bash
set -e

sudo apt update

sudo apt install -y \
    ros-humble-rclpy \
    ros-humble-cv-bridge \
    ros-humble-sensor-msgs \
    ros-humble-std-msgs
