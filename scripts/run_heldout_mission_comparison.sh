#!/usr/bin/env bash

set -e

PROJECT_DIR="$HOME/ros2_ws/src/uav_iqa_ddqn"
VENV_PATH="${UAV_VENV:-$HOME/venvs/lar_iqa_wsl}"

RESULTS_DIR="$PROJECT_DIR/evaluation/results"
FIGURES_DIR="$PROJECT_DIR/evaluation/figures/heldout_mission"

DDQN_SEED="${DDQN_SEED:-0}"
PPO_SEED="${PPO_SEED:-0}"

DDQN_CHECKPOINT="$PROJECT_DIR/rl/checkpoints/DDQN/seed${DDQN_SEED}/best_policy.pth"
PPO_CHECKPOINT="$PROJECT_DIR/rl/checkpoints/PPO/seed${PPO_SEED}/best_policy.pth"

# Safety timeout per complete held-out mission.
MAX_TIME_S="${MAX_TIME_S:-1800}"


# ============================================================
# ENVIRONMENT
# ============================================================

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

mkdir -p "$RESULTS_DIR"
mkdir -p "$FIGURES_DIR"


# ============================================================
# CHECKS
# ============================================================

echo
echo "========================================"
echo " HELD-OUT QGC MISSION COMPARISON"
echo "========================================"
echo "DDQN seed : $DDQN_SEED"
echo "PPO seed  : $PPO_SEED"
echo "Timeout   : $MAX_TIME_S s/controller"
echo
echo "IMPORTANT:"
echo "Use a NEW QGroundControl mission that was"
echo "not used during DDQN/PPO training."
echo
echo "Each controller must start from the same"
echo "initial simulation conditions."
echo "========================================"
echo

if ! ros2 topic list | grep -qx "/lar_iqa/score"; then
    echo "ERROR: /lar_iqa/score is unavailable."
    echo "Start PX4/Gazebo and LAR-IQA first."
    exit 1
fi

if ! ros2 topic list | grep -qx "/uav/wind_speed"; then
    echo "ERROR: /uav/wind_speed is unavailable."
    exit 1
fi

echo "[CHECK] ROS simulation topics OK"


# ============================================================
# FIXED
# ============================================================

echo
echo "========================================"
echo " HELD-OUT MISSION: FIXED"
echo "========================================"

python3 -u evaluation/run_heldout_mission.py \
    --controller fixed \
    --max_time_s "$MAX_TIME_S" \
    --output "$RESULTS_DIR/heldout_fixed.csv"

echo
echo "FIXED COMPLETE"
echo
echo "Reset the SAME simulation and QGC mission."
echo

read -r -p "Press Enter when ready for PID..."


# ============================================================
# PID
# ============================================================

echo
echo "========================================"
echo " HELD-OUT MISSION: PID"
echo "========================================"

python3 -u evaluation/run_heldout_mission.py \
    --controller pid \
    --max_time_s "$MAX_TIME_S" \
    --output "$RESULTS_DIR/heldout_pid.csv"

echo
echo "PID COMPLETE"
echo
echo "Reset the SAME simulation and QGC mission."
echo


# ============================================================
# DDQN CHECK
# ============================================================

if [ ! -f "$DDQN_CHECKPOINT" ]; then
    echo "ERROR: DDQN checkpoint not found:"
    echo "$DDQN_CHECKPOINT"
    exit 1
fi

read -r -p "Press Enter when ready for DDQN..."


# ============================================================
# DDQN
# ============================================================

echo
echo "========================================"
echo " HELD-OUT MISSION: DDQN"
echo "========================================"

python3 -u evaluation/run_heldout_mission.py \
    --controller ddqn \
    --checkpoint "$DDQN_CHECKPOINT" \
    --max_time_s "$MAX_TIME_S" \
    --output "$RESULTS_DIR/heldout_ddqn.csv"

echo
echo "DDQN COMPLETE"
echo
echo "Reset the SAME simulation and QGC mission."
echo


# ============================================================
# PPO CHECK
# ============================================================

if [ ! -f "$PPO_CHECKPOINT" ]; then
    echo "ERROR: PPO checkpoint not found:"
    echo "$PPO_CHECKPOINT"
    exit 1
fi

read -r -p "Press Enter when ready for PPO..."


# ============================================================
# PPO
# ============================================================

echo
echo "========================================"
echo " HELD-OUT MISSION: PPO"
echo "========================================"

python3 -u evaluation/run_heldout_mission.py \
    --controller ppo \
    --checkpoint "$PPO_CHECKPOINT" \
    --max_time_s "$MAX_TIME_S" \
    --output "$RESULTS_DIR/heldout_ppo.csv"

echo
echo "PPO COMPLETE"


# ============================================================
# ANALYSIS
# ============================================================

echo
echo "========================================"
echo " ANALYZING HELD-OUT MISSIONS"
echo "========================================"

python3 evaluation/analyze_heldout_mission.py \
    "$RESULTS_DIR/heldout_fixed.csv" \
    "$RESULTS_DIR/heldout_pid.csv" \
    "$RESULTS_DIR/heldout_ddqn.csv" \
    "$RESULTS_DIR/heldout_ppo.csv" \
    --output_dir "$FIGURES_DIR"


# ============================================================
# DONE
# ============================================================

echo
echo "========================================"
echo " HELD-OUT COMPARISON COMPLETE"
echo "========================================"
echo
echo "Logs:"
echo "$RESULTS_DIR/heldout_fixed.csv"
echo "$RESULTS_DIR/heldout_pid.csv"
echo "$RESULTS_DIR/heldout_ddqn.csv"
echo "$RESULTS_DIR/heldout_ppo.csv"
echo
echo "Summary + figures:"
echo "$FIGURES_DIR"
