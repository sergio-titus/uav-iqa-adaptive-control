#!/usr/bin/env bash

set -e

PROJECT_DIR="$HOME/ros2_ws/src/uav_iqa_ddqn"
VENV_PATH="${UAV_VENV:-$HOME/venvs/lar_iqa_wsl}"

# ============================================================
# USER SETTINGS
# ============================================================

# Number of evaluation episodes per controller.
# Each episode = 50 control steps.
EVAL_EPISODES="${EVAL_EPISODES:-200}"

STEPS_PER_EPISODE=50

# Choose which trained seed/checkpoint to evaluate.
DDQN_SEED="${DDQN_SEED:-0}"
PPO_SEED="${PPO_SEED:-0}"

DDQN_CHECKPOINT="$PROJECT_DIR/rl/checkpoints/DDQN/seed${DDQN_SEED}/best_policy.pth"
PPO_CHECKPOINT="$PROJECT_DIR/rl/checkpoints/PPO/seed${PPO_SEED}/best_policy.pth"

RESULTS_DIR="$PROJECT_DIR/evaluation/results"
FIGURES_DIR="$PROJECT_DIR/evaluation/figures/controller_comparison"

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
# PRE-FLIGHT CHECKS
# ============================================================

echo
echo "========================================"
echo " FINAL CONTROLLER EVALUATION"
echo "========================================"
echo "Episodes/controller : $EVAL_EPISODES"
echo "Steps/episode       : $STEPS_PER_EPISODE"
echo "DDQN seed           : $DDQN_SEED"
echo "PPO seed            : $PPO_SEED"
echo "========================================"
echo

echo "[CHECK] ROS topics..."

if ! ros2 topic list | grep -qx "/lar_iqa/score"; then
    echo "ERROR: /lar_iqa/score is not available."
    echo "Start Gazebo/PX4 and the LAR-IQA ROS node first."
    exit 1
fi

if ! ros2 topic list | grep -qx "/uav/wind_speed"; then
    echo "ERROR: /uav/wind_speed is not available."
    exit 1
fi

echo "[CHECK] simulation topics OK"

# ============================================================
# FIXED
# ============================================================

echo
echo "========================================"
echo " EVALUATING FIXED"
echo "========================================"

python3 -u evaluation/run_controller_evaluation.py \
    --controller fixed \
    --episodes "$EVAL_EPISODES" \
    --steps "$STEPS_PER_EPISODE" \
    --output "$RESULTS_DIR/fixed_evaluation.csv"

echo
echo "Fixed evaluation complete."
echo "Reset/restart the simulation if required before continuing."
echo

read -r -p "Press Enter when the UAV simulation is ready for PID..."

# ============================================================
# PID
# ============================================================

echo
echo "========================================"
echo " EVALUATING PID"
echo "========================================"

python3 -u evaluation/run_controller_evaluation.py \
    --controller pid \
    --episodes "$EVAL_EPISODES" \
    --steps "$STEPS_PER_EPISODE" \
    --output "$RESULTS_DIR/pid_evaluation.csv"

echo
echo "PID evaluation complete."
echo

# ============================================================
# DDQN CHECKPOINT
# ============================================================

if [ ! -f "$DDQN_CHECKPOINT" ]; then
    echo "ERROR: DDQN checkpoint not found:"
    echo "$DDQN_CHECKPOINT"
    exit 1
fi

read -r -p "Press Enter when the UAV simulation is ready for DDQN..."

# ============================================================
# DDQN
# ============================================================

echo
echo "========================================"
echo " EVALUATING DDQN"
echo "========================================"

python3 -u evaluation/run_controller_evaluation.py \
    --controller ddqn \
    --episodes "$EVAL_EPISODES" \
    --steps "$STEPS_PER_EPISODE" \
    --checkpoint "$DDQN_CHECKPOINT" \
    --output "$RESULTS_DIR/ddqn_evaluation.csv"

echo
echo "DDQN evaluation complete."
echo

# ============================================================
# PPO CHECKPOINT
# ============================================================

if [ ! -f "$PPO_CHECKPOINT" ]; then
    echo "ERROR: PPO checkpoint not found:"
    echo "$PPO_CHECKPOINT"
    exit 1
fi

read -r -p "Press Enter when the UAV simulation is ready for PPO..."

# ============================================================
# PPO
# ============================================================

echo
echo "========================================"
echo " EVALUATING PPO"
echo "========================================"

python3 -u evaluation/run_controller_evaluation.py \
    --controller ppo \
    --episodes "$EVAL_EPISODES" \
    --steps "$STEPS_PER_EPISODE" \
    --checkpoint "$PPO_CHECKPOINT" \
    --output "$RESULTS_DIR/ppo_evaluation.csv"

echo
echo "PPO evaluation complete."

# ============================================================
# SUMMARY
# ============================================================

echo
echo "========================================"
echo " BUILDING SUMMARY"
echo "========================================"

python3 evaluation/summarize_controller_results.py \
    "$RESULTS_DIR/fixed_evaluation.csv" \
    "$RESULTS_DIR/pid_evaluation.csv" \
    "$RESULTS_DIR/ddqn_evaluation.csv" \
    "$RESULTS_DIR/ppo_evaluation.csv" \
    --output "$RESULTS_DIR/controller_summary.csv"

# ============================================================
# FIGURES
# ============================================================

echo
echo "========================================"
echo " BUILDING FIGURES"
echo "========================================"

python3 evaluation/plot_controller_comparison.py \
    "$RESULTS_DIR/fixed_evaluation.csv" \
    "$RESULTS_DIR/pid_evaluation.csv" \
    "$RESULTS_DIR/ddqn_evaluation.csv" \
    "$RESULTS_DIR/ppo_evaluation.csv" \
    --output_dir "$FIGURES_DIR"

echo
echo "========================================"
echo " FINAL EVALUATION COMPLETE"
echo "========================================"
echo
echo "Summary:"
echo "$RESULTS_DIR/controller_summary.csv"
echo
echo "Figures:"
echo "$FIGURES_DIR"
