#!/usr/bin/env bash

set -euo pipefail


# ============================================================
# PROJECT
# ============================================================

PROJECT_ROOT="$HOME/ros2_ws/src/uav_iqa_ddqn"

cd "$PROJECT_ROOT"

source "$HOME/venvs/lar_iqa_wsl/bin/activate"

export PYTHONPATH="$PROJECT_ROOT:${PYTHONPATH:-}"


# ============================================================
# FINAL EVALUATION SETTINGS
# ============================================================

# One continuous mission per controller.
EVAL_EPISODES=1

# 50 warm-up steps = 30 s
# 500 analysed steps = 300 s
#
# Total logged:
# 550 x 0.6 s = 330 s
#
# Later the first 50 steps will be discarded.
TOTAL_STEPS=550

WARMUP_STEPS=50
ANALYSIS_STEPS=500

QUALITY_TARGET=0.70

RESULT_DIR="$PROJECT_ROOT/evaluation/results/final_controller_eval"

mkdir -p "$RESULT_DIR"


# ============================================================
# HEADER
# ============================================================

echo
echo "======================================================================"
echo " FINAL CONTROLLER EVALUATION"
echo "======================================================================"
echo
echo "Controllers:"
echo "  1. Fixed"
echo "  2. PID"
echo "  3. DDQN seed 0"
echo "  4. DDQN seed 1"
echo "  5. DDQN seed 2"
echo "  6. PPO seed 0"
echo "  7. PPO seed 1"
echo "  8. PPO seed 2"
echo
echo "Protocol:"
echo "  Episodes             : $EVAL_EPISODES"
echo "  Total steps/run      : $TOTAL_STEPS"
echo "  Warm-up steps        : $WARMUP_STEPS"
echo "  Analysed steps       : $ANALYSIS_STEPS"
echo "  Step interval        : 0.6 s"
echo "  Warm-up duration     : 30 s"
echo "  Analysed duration    : 300 s"
echo "  Quality target       : $QUALITY_TARGET"
echo "  Altitude             : 10-60 m"
echo "  Speed                : 1-10 m/s"
echo "  Initial command      : 25 m / 4 m/s"
echo
echo "PID:"
echo "  Kp                   : 12.0"
echo "  Ki                   : 0.5"
echo "  Kd                   : 2.0"
echo
echo "Results:"
echo "  $RESULT_DIR"
echo
echo "======================================================================"


# ============================================================
# RESET / PREPARATION PROMPT
# ============================================================

prepare_next_run () {

    local NAME="$1"

    echo
    echo "======================================================================"
    echo " PREPARE FOR: $NAME"
    echo "======================================================================"
    echo
    echo "Before continuing:"
    echo
    echo "  - restore/restart the UAV simulation if required"
    echo "  - make sure PX4/SITL is ready"
    echo "  - make sure Gazebo is running normally"
    echo "  - make sure the same QGC survey mission is loaded"
    echo "  - make sure LAR-IQA is running"
    echo "  - UAV evaluation will start from:"
    echo "        altitude command = 25 m"
    echo "        speed command    = 4 m/s"
    echo
    echo "Natural wind/light/haze variation remains enabled."
    echo

    read -r -p "Press Enter when ready to run $NAME..."
}


# ============================================================
# RUN FUNCTION
# ============================================================

run_eval () {

    local NAME="$1"
    shift

    echo
    echo "======================================================================"
    echo " RUNNING: $NAME"
    echo "======================================================================"
    echo

    python3 -u evaluation/run_controller_evaluation.py \
        "$@" \
        --episodes "$EVAL_EPISODES" \
        --steps "$TOTAL_STEPS"

    echo
    echo "======================================================================"
    echo " COMPLETE: $NAME"
    echo "======================================================================"
}


# ============================================================
# REMOVE OLD FINAL RESULTS
# ============================================================

echo
read -r -p \
"Delete existing final evaluation CSVs before starting? [y/N] " ANSWER

if [[ "$ANSWER" == "y" || "$ANSWER" == "Y" ]]; then

    rm -f \
        "$RESULT_DIR/fixed_evaluation.csv" \
        "$RESULT_DIR/pid_evaluation.csv" \
        "$RESULT_DIR/ddqn_seed0_evaluation.csv" \
        "$RESULT_DIR/ddqn_seed1_evaluation.csv" \
        "$RESULT_DIR/ddqn_seed2_evaluation.csv" \
        "$RESULT_DIR/ppo_seed0_evaluation.csv" \
        "$RESULT_DIR/ppo_seed1_evaluation.csv" \
        "$RESULT_DIR/ppo_seed2_evaluation.csv"

    echo "Old final evaluation CSVs removed."

fi


# ============================================================
# FIXED
# ============================================================

prepare_next_run "FIXED"

run_eval \
    "FIXED" \
    --controller fixed \
    --output "$RESULT_DIR/fixed_evaluation.csv"


# ============================================================
# PID
# ============================================================

prepare_next_run "PID"

run_eval \
    "PID" \
    --controller pid \
    --output "$RESULT_DIR/pid_evaluation.csv"


# ============================================================
# DDQN SEED 0
# ============================================================

prepare_next_run "DDQN SEED 0"

run_eval \
    "DDQN SEED 0" \
    --controller ddqn \
    --checkpoint \
    "$PROJECT_ROOT/rl/checkpoints/DDQN/seed0/best_policy.pth" \
    --output \
    "$RESULT_DIR/ddqn_seed0_evaluation.csv"


# ============================================================
# DDQN SEED 1
# ============================================================

prepare_next_run "DDQN SEED 1"

run_eval \
    "DDQN SEED 1" \
    --controller ddqn \
    --checkpoint \
    "$PROJECT_ROOT/rl/checkpoints/DDQN/seed1/best_policy.pth" \
    --output \
    "$RESULT_DIR/ddqn_seed1_evaluation.csv"


# ============================================================
# DDQN SEED 2
# ============================================================

prepare_next_run "DDQN SEED 2"

run_eval \
    "DDQN SEED 2" \
    --controller ddqn \
    --checkpoint \
    "$PROJECT_ROOT/rl/checkpoints/DDQN/seed2/best_policy.pth" \
    --output \
    "$RESULT_DIR/ddqn_seed2_evaluation.csv"


# ============================================================
# PPO SEED 0
# ============================================================

prepare_next_run "PPO SEED 0"

run_eval \
    "PPO SEED 0" \
    --controller ppo \
    --checkpoint \
    "$PROJECT_ROOT/rl/checkpoints/PPO/seed0/best_policy.pth" \
    --output \
    "$RESULT_DIR/ppo_seed0_evaluation.csv"


# ============================================================
# PPO SEED 1
# ============================================================

prepare_next_run "PPO SEED 1"

run_eval \
    "PPO SEED 1" \
    --controller ppo \
    --checkpoint \
    "$PROJECT_ROOT/rl/checkpoints/PPO/seed1/best_policy.pth" \
    --output \
    "$RESULT_DIR/ppo_seed1_evaluation.csv"


# ============================================================
# PPO SEED 2
# ============================================================

prepare_next_run "PPO SEED 2"

run_eval \
    "PPO SEED 2" \
    --controller ppo \
    --checkpoint \
    "$PROJECT_ROOT/rl/checkpoints/PPO/seed2/best_policy.pth" \
    --output \
    "$RESULT_DIR/ppo_seed2_evaluation.csv"


# ============================================================
# FINISHED
# ============================================================

echo
echo "======================================================================"
echo " ALL FINAL CONTROLLER EVALUATIONS COMPLETED"
echo "======================================================================"
echo

ls -lh "$RESULT_DIR"

echo
echo "Expected files:"
echo
echo "  fixed_evaluation.csv"
echo "  pid_evaluation.csv"
echo "  ddqn_seed0_evaluation.csv"
echo "  ddqn_seed1_evaluation.csv"
echo "  ddqn_seed2_evaluation.csv"
echo "  ppo_seed0_evaluation.csv"
echo "  ppo_seed1_evaluation.csv"
echo "  ppo_seed2_evaluation.csv"
echo
echo "IMPORTANT:"
echo "  During analysis, discard the first $WARMUP_STEPS steps"
echo "  from every run and analyse the following $ANALYSIS_STEPS steps."
echo
echo "======================================================================"
