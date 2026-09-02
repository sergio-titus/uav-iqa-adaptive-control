# Perception-Driven UAV Control for Image-Quality-Aware Agricultural Monitoring Using Reinforcement Learning

This repository contains the implementation accompanying the research study:

**Perception-Driven UAV Control for Image-Quality-Aware Agricultural Monitoring Using DDQN and PPO**

The framework integrates no-reference image-quality assessment, reinforcement-learning-based UAV control, PX4/Gazebo simulation, and downstream agricultural vision evaluation.

## Overview

The proposed framework continuously evaluates UAV imagery using the **GloTAR no-reference image-quality assessment model** and adapts UAV altitude and forward speed according to the observed image quality.

Two deep reinforcement-learning controllers are implemented:

- Deep Double Q-Network (DDQN)
- Proximal Policy Optimization (PPO)

Fixed-altitude and PID controllers are also included as baseline control strategies.

The RL controller uses a discrete action space combining altitude and forward-speed adjustments. The objective is to maintain task-sufficient image quality while preserving efficient UAV operation.

## System Architecture

The framework consists of four main components:

1. **Perception and image-quality assessment** — UAV imagery is evaluated using GloTAR.
2. **Decision making** — DDQN or PPO selects an altitude/speed adjustment.
3. **Flight control** — commands are transmitted to the simulated UAV through PX4 and MAVSDK.
4. **Agricultural environment** — the UAV operates in a Gazebo-based agricultural monitoring environment.

The resulting closed-loop architecture enables image quality to directly influence UAV flight behavior.

## GloTAR Image-Quality Assessment

GloTAR provides a normalized no-reference image-quality score used as feedback by the controller.

The ROS 2 implementation is provided in:

```text
iqa/glotar_ros_node.py
```

For compatibility with the experimental control pipeline, the normalized GloTAR quality score is published through:

```text
/lar_iqa/score
```

GloTAR inference latency is published through:

```text
/glotar/latency_ms
```

The controller uses an operational image-quality target of:

```text
Q_target = 0.45
```

## Reinforcement-Learning Environment

The UAV control environment is implemented in:

```text
rl/uav_iqa_env.py
```

The environment integrates image-quality feedback with UAV flight and mission information.

The control action space combines:

```text
Altitude change: {-1, 0, +1} m
Speed change:    {-1, 0, +1} m/s
```

resulting in nine discrete control actions.

The operational limits are:

```text
Altitude: 10–60 m
Speed:     1–10 m/s
```

Training starts from an altitude of 15 m and a forward speed of 4 m/s.

## Reward Function

The common quality-efficiency reward used for DDQN and PPO is implemented in:

```text
rl/reward.py
```

The reward jointly considers:

- image quality,
- low-quality deficit,
- altitude efficiency,
- forward-speed efficiency.

The reward is designed so that efficiency incentives become fully active only after sufficient image quality has been achieved.

The principal quality parameters are:

```text
Quality target:     Q_target = 0.45
Quality saturation: Q_sat    = 0.55
```

A quality gate prevents the controller from receiving full altitude and speed efficiency rewards when image quality is insufficient.

## Reinforcement-Learning Controllers

### DDQN

The DDQN training implementation is provided in:

```text
rl/train_ddqn.py
```

### PPO

The PPO training implementation is provided in:

```text
rl/train_ppo.py
```

Both algorithms use the same UAV environment, action space, image-quality feedback, and quality-efficiency reward formulation.

## Baseline Controllers

The repository also contains conventional control components under:

```text
controllers/
```

These include the PID-based controller used for comparison with the reinforcement-learning approaches.

A fixed-flight strategy is additionally evaluated as a non-adaptive reference controller.

## Agricultural Simulation Environment

The Gazebo agricultural environment used in the experiments is provided in:

```text
world/farm_final_world.world
```

The environment supports UAV image acquisition under changing visual and environmental conditions.

The simulation framework integrates:

- Gazebo,
- PX4 SITL,
- ROS 2,
- MAVSDK.

## Mission Execution

Waypoint-based mission execution is implemented in:

```text
mission/qgc_route_follower.py
```

The agricultural survey mission follows a predefined waypoint route while the image-quality-aware controller independently adapts altitude and forward speed.

## Repository Structure

```text
.
├── configs/
│   ├── control.yaml
│   ├── env.yaml
│   └── training.yaml
│
├── controllers/
│
├── iqa/
│   └── glotar_ros_node.py
│
├── mission/
│   └── qgc_route_follower.py
│
├── rl/
│   ├── reward.py
│   ├── train_ddqn.py
│   ├── train_ppo.py
│   └── uav_iqa_env.py
│
├── world/
│   └── farm_final_world.world
│
├── evaluation/
│   ├── run_controller_evaluation.py
│   └── publication/
│       ├── analyze_controller_performance.py
│       ├── analyze_training_performance.py
│       ├── evaluate_iqa_runtime.py
│       ├── reward_sensitivity_analysis.py
│       └── downstream/
│           ├── generate_degradations.py
│           ├── calibrate_glotar.py
│           ├── evaluate_cnn.py
│           ├── evaluate_yolo.py
│           └── analyze_quality_task_relationship.py
│
├── weights/
│   ├── DDQN/
│   ├── PPO/
│   ├── cnn_potato_disease.pth
│   └── yolo_potato_pest.pt
│
├── scripts/
│
├── README.md
└── .gitignore
```

## Pretrained Weights

The best trained policies from the three experimental seeds are provided for both reinforcement-learning algorithms.

### DDQN

```text
weights/DDQN/seed0_best.pth
weights/DDQN/seed1_best.pth
weights/DDQN/seed2_best.pth
```

### PPO

```text
weights/PPO/seed0_best.pth
weights/PPO/seed1_best.pth
weights/PPO/seed2_best.pth
```

The downstream agricultural vision models are also provided:

```text
weights/cnn_potato_disease.pth
weights/yolo_potato_pest.pt
```

Intermediate training checkpoints and resume files are intentionally excluded.

## Training

Training parameters are defined in:

```text
configs/training.yaml
configs/control.yaml
configs/env.yaml
```

### Train DDQN

```bash
python3 -m rl.train_ddqn
```

### Train PPO

```bash
python3 -m rl.train_ppo
```

Multi-seed training can be launched using the training scripts provided under:

```text
scripts/
```

## Controller Evaluation

The common controller evaluation pipeline is implemented in:

```text
evaluation/run_controller_evaluation.py
```

It supports evaluation of:

- Fixed control
- PID
- DDQN
- PPO

The publication-oriented controller analysis is provided in:

```text
evaluation/publication/analyze_controller_performance.py
```

## Training Analysis

RL training behavior can be analyzed using:

```text
evaluation/publication/analyze_training_performance.py
```

This script supports analysis of the training behavior of DDQN and PPO across experimental seeds.

## Reward Sensitivity Analysis

The reward-weight sensitivity analysis is provided in:

```text
evaluation/publication/reward_sensitivity_analysis.py
```

The analysis evaluates the robustness of the reward-based DDQN/PPO comparison under perturbations of key reward coefficients.

## GloTAR Runtime Evaluation

Runtime characterization of the GloTAR image-quality component is implemented in:

```text
evaluation/publication/evaluate_iqa_runtime.py
```

This enables measurement of image-quality inference latency within the UAV control pipeline.

## Downstream Agricultural Vision Evaluation

The downstream evaluation scripts are located in:

```text
evaluation/publication/downstream/
```

They include:

```text
generate_degradations.py
calibrate_glotar.py
evaluate_cnn.py
evaluate_yolo.py
analyze_quality_task_relationship.py
```

These scripts support controlled degradation experiments and evaluation of the relationship between GloTAR image-quality scores and downstream agricultural computer-vision performance.

The downstream tasks include:

- CNN-based crop-health classification
- YOLO-based potato pest detection

Raw datasets and generated degraded images are not redistributed in this repository.

## Software Environment

The framework was developed using:

- Ubuntu
- ROS 2 Humble
- Gazebo
- PX4 SITL
- MAVSDK
- Python
- PyTorch
- OpenCV
- Ultralytics YOLO

The exact installation of ROS 2, PX4, Gazebo, and MAVSDK may depend on the host system.

## Data Availability

Raw agricultural image datasets are not redistributed through this repository.

Users wishing to reproduce the downstream experiments should obtain the corresponding datasets from their original sources and configure their local dataset paths accordingly.

Generated evaluation images, intermediate experiment outputs, CSV result files, and publication figures are intentionally excluded from the repository.

## Code Availability

The source code, configuration files, trained models, simulation environment, and evaluation scripts associated with the study are publicly available at:

https://github.com/sergio-titus/uav-iqa-adaptive-control

## Authors

**Koffi Titus Sergio Aglin**  
Pan African University Institute for Basic Sciences, Technology and Innovation (PAUSTI)

**Anthony K. Muchiri**  
Jomo Kenyatta University of Agriculture and Technology (JKUAT)

**Celestin Nkundineza**  
University of Rwanda

## Citation

If you use this repository or framework in your research, please cite the associated paper:

> K. T. S. Aglin, A. K. Muchiri, and C. Nkundineza,  
> “Perception-Driven UAV Control for Image-Quality-Aware Agricultural Monitoring Using DDQN and PPO.”

The complete journal citation and DOI will be added after publication.

## License

Please refer to the repository license for information regarding use, modification, and redistribution.
