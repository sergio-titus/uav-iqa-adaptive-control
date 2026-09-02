#!/usr/bin/env bash

set -e

PROJECT_DIR="$HOME/ros2_ws/src/uav_iqa_ddqn"
VENV_PATH="$HOME/venvs/lar_iqa_wsl"

# ============================================================
# SETTINGS
# ============================================================

EPISODES="${EPISODES:-1000}"

SEEDS=(
    0
    1
    2
)

LOG_DIR="$PROJECT_DIR/rl/training_logs"

mkdir -p "$LOG_DIR"

# ============================================================
# ENVIRONMENT
# ============================================================

source /opt/ros/humble/setup.bash

source "$VENV_PATH/bin/activate"

cd "$PROJECT_DIR"

export PYTHONPATH="$PROJECT_DIR:$PYTHONPATH"

export LAR_IQA_ROOT=/mnt/c/Users/User/LAR-IQA/LAR-IQA-main

# ============================================================
# HEADER
# ============================================================

echo
echo "=============================================="
echo " FULL RL TRAINING — DDQN + PPO"
echo "=============================================="
echo "Episodes per seed : $EPISODES"
echo "Seeds             : ${SEEDS[*]}"
echo "Algorithms        : DDQN, PPO"
echo "Execution         : sequential"
echo "=============================================="
echo

echo "IMPORTANT:"
echo "PX4/Gazebo, QGroundControl and LAR-IQA must"
echo "already be running and stable."
echo

# ============================================================
# DDQN
# ============================================================

echo
echo "=============================================="
echo " DDQN — 3 SEEDS"
echo "=============================================="

for SEED in "${SEEDS[@]}"
do

    echo
    echo "----------------------------------------------"
    echo " DDQN SEED $SEED"
    echo " Episodes: $EPISODES"
    echo "----------------------------------------------"

    START_TIME=$(date +%s)

    python3 -u rl/train_ddqn.py \
        --seed "$SEED" \
        --episodes "$EPISODES" \
        2>&1 | tee \
        "$LOG_DIR/ddqn_seed${SEED}.log"

    END_TIME=$(date +%s)

    ELAPSED=$((END_TIME - START_TIME))

    echo
    echo "DDQN seed $SEED finished."
    echo "Elapsed: $ELAPSED seconds"

done

# ============================================================
# PPO
# ============================================================

echo
echo "=============================================="
echo " PPO — 3 SEEDS"
echo "=============================================="

for SEED in "${SEEDS[@]}"
do

    echo
    echo "----------------------------------------------"
    echo " PPO SEED $SEED"
    echo " Episodes: $EPISODES"
    echo "----------------------------------------------"

    START_TIME=$(date +%s)

    python3 -u rl/train_ppo.py \
        --seed "$SEED" \
        --episodes "$EPISODES" \
        2>&1 | tee \
        "$LOG_DIR/ppo_seed${SEED}.log"

    END_TIME=$(date +%s)

    ELAPSED=$((END_TIME - START_TIME))

    echo
    echo "PPO seed $SEED finished."
    echo "Elapsed: $ELAPSED seconds"

done

# ============================================================
# DONE
# ============================================================

echo
echo "=============================================="
echo " ALL RL TRAINING COMPLETE"
echo "=============================================="
echo
echo "DDQN:"
echo "  seed 0"
echo "  seed 1"
echo "  seed 2"
echo
echo "PPO:"
echo "  seed 0"
echo "  seed 1"
echo "  seed 2"
echo
echo "Logs:"
echo "$LOG_DIR"
echo
echo "Checkpoints:"
echo "$PROJECT_DIR/rl/checkpoints"
echo
