#!/usr/bin/env bash

set -e

PROJECT_DIR="$HOME/ros2_ws/src/uav_iqa_ddqn"
VENV_PATH="${UAV_VENV:-$HOME/venvs/lar_iqa_wsl}"

source /opt/ros/humble/setup.bash

if [ -f "$VENV_PATH/bin/activate" ]; then
    source "$VENV_PATH/bin/activate"
else
    echo "ERROR: Python environment not found:"
    echo "$VENV_PATH"
    exit 1
fi

cd "$PROJECT_DIR"

export PYTHONPATH="$PROJECT_DIR:$PYTHONPATH"

for SEED in 0 1 2
do
    echo
    echo "========================================"
    echo " DDQN TRAINING - SEED ${SEED}"
    echo "========================================"

    python3 -u rl/train_ddqn.py \
        --seed "$SEED" \
        --episodes 1000

    echo
    echo "===== DDQN SEED ${SEED} COMPLETE ====="
done

echo
echo "========================================"
echo " ALL DDQN SEEDS COMPLETE"
echo "========================================"
