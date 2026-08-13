# Image-Quality-Aware Adaptive UAV Control for Precision Agriculture

An autonomous UAV simulation and reinforcement learning framework for image-quality-aware aerial data acquisition in precision agriculture.

The framework integrates PX4 SITL, Gazebo Classic, QGroundControl, ROS 2, LAR-IQA, and adaptive flight control to investigate how a UAV can jointly optimize image quality, flight altitude, and flight speed during agricultural survey missions.

The principal controller comparison includes:

- Fixed-altitude control
- PID quality-feedback control
- Double Deep Q-Network (DDQN)
- Proximal Policy Optimization (PPO)

Image quality is evaluated online using LAR-IQA. YOLO pest detection and CNN disease classification are used independently as downstream tasks for offline degradation benchmarking.

---

## 1. Research Objective

Aerial image acquisition involves an important trade-off between image quality and operational efficiency.

Lower altitude and lower flight speed can improve image acquisition conditions, but they may reduce area coverage and increase mission duration. Conversely, higher altitude and higher speed improve operational efficiency but may degrade the usefulness of the acquired imagery.

This project investigates whether adaptive controllers, particularly reinforcement learning agents, can learn operating policies that:

1. preserve useful image quality;
2. exploit higher flight speed when image quality permits;
3. exploit higher altitude for increased spatial coverage when image quality permits; and
4. adapt to changing acquisition and environmental conditions.

Image quality has the highest priority.

A LAR-IQA score of approximately `0.65` is used as the minimum desired quality level. The interval `0.65–0.70` is treated as an efficient operating region for evaluation and reporting.

For DDQN and PPO, no explicit rule maps image quality to altitude or speed actions. The agents learn the relationship among image quality, altitude, speed, environmental conditions, and reward through interaction with the simulation environment.

---

## 2. System Architecture

The experimental pipeline is organized as:

```text
QGroundControl
      |
      v
QGC Survey Mission
      |
      v
PX4 SITL + Gazebo Classic
      |
      +----------------------+
      |                      |
      v                      v
UAV Telemetry           Camera Stream
      |                      |
      |                      v
      |                   ROS 2
      |                      |
      |                      v
      |                   LAR-IQA
      |                      |
      +----------+-----------+
                 |
                 v
        Controller / RL Agent
                 |
        +--------+--------+
        |                 |
        v                 v
    Altitude            Speed
     Command            Command
        |                 |
        +--------+--------+
                 |
                 v
              PX4
```

Navigation geometry is provided externally by a QGroundControl mission. The adaptive controller does not redesign the survey route. It modifies flight altitude and speed while the UAV follows the prescribed mission geometry.

---

## 3. Main Components

### PX4 SITL

PX4 Software-In-The-Loop provides the simulated autopilot and vehicle dynamics.

### Gazebo Classic

Gazebo Classic provides the agricultural simulation environment, UAV model, camera sensing, and environmental interaction.

The repository includes:

```text
world/farm_final_world.world
world/farm_diagnostic_empty.world
```

### QGroundControl

QGroundControl is used to define the agricultural survey mission.

The framework downloads the QGC mission and converts its geographic mission geometry into the local coordinate representation used by the controller.

### ROS 2 Humble

ROS 2 provides communication between the camera acquisition pipeline, image-quality assessment node, simulation environment, and controller.

### MAVSDK

MAVSDK provides the interface between the Python control environment and PX4.

### LAR-IQA

LAR-IQA provides no-reference image-quality assessment.

The ROS 2 IQA pipeline publishes a scalar image-quality score that becomes part of the controller observation.

Example topic:

```text
/lar_iqa/score
```

### YOLO

YOLO is used as a downstream pest-detection task during offline degradation evaluation.

It is not used directly as the RL reward.

### CNN Disease Classifier

A CNN-based potato disease classifier provides a second independent downstream computer-vision task for offline image degradation analysis.

---

## 4. Repository Structure

```text
uav_iqa_ddqn/
|
├── assets/
│   ├── figures/
│   ├── screenshots/
│   └── videos/
|
├── configs/
│   ├── cnn.yaml
│   ├── control.yaml
│   ├── env.yaml
│   ├── training.yaml
│   ├── yolo.yaml
│   └── yolo_benchmark.yaml
|
├── controllers/
│   ├── fixed_altitude.py
│   ├── pid_controller.py
│   └── quality_feedback.py
|
├── detection/
│   ├── potato_disease_cnn.py
│   └── potato_yolo.py
|
├── evaluation/
│   ├── degradation/
│   ├── results/
│   ├── flight_logger.py
│   ├── run_controller_evaluation.py
│   ├── summarize_controller_results.py
│   ├── plot_controller_comparison.py
│   ├── run_heldout_mission.py
│   └── analyze_heldout_mission.py
|
├── iqa/
│   ├── lar_iqa_ros_node.py
│   ├── lar_iqa_scorer.py
│   └── test_lar_iqa_ros.py
|
├── mission/
│   └── qgc_route_follower.py
|
├── models/
│   ├── cnn/
│   └── yolo/
|
├── rl/
│   ├── reward.py
│   ├── train_ddqn.py
│   ├── train_ppo.py
│   └── uav_lar_iqa_env.py
|
├── scripts/
│   ├── run_lar_iqa.sh
│   ├── setup_python_env.sh
│   ├── setup_ros_dependencies.sh
│   ├── test_fixed_controller.py
│   ├── test_pid_controller.py
│   ├── test_quality_feedback.py
│   ├── train_ddqn_3seeds.sh
│   ├── train_ppo_3seeds.sh
│   └── run_heldout_mission_comparison.sh
|
├── tools/
|
├── world/
│   ├── farm_diagnostic_empty.world
│   └── farm_final_world.world
|
├── mission_waypoints.yaml
├── requirements.txt
└── README.md
```

---

## 5. Control Problem

The adaptive control problem considers two controllable flight variables:

```text
Altitude
Speed
```

The QGC route determines horizontal mission geometry.

The controller therefore solves an acquisition-control problem rather than a path-planning problem.

The observation contains information related to the current acquisition and flight state, including image quality, altitude, speed, environmental state, and route progress.

The current environment exposes:

```text
Observation dimension : 11
Discrete actions       : 9
```

The discrete action space allows combinations of altitude and speed adjustments.

---

## 6. Image-Quality Objective

The desired minimum quality is:

```text
Q_target = 0.65
```

The control objective is not simply to maximize image quality regardless of mission efficiency.

For example, an extremely high image-quality score obtained only by flying unnecessarily low and slowly may be operationally inferior to an acceptable image-quality score obtained at greater altitude and speed.

The reward therefore combines:

```text
image quality
+
altitude utility
+
speed utility
-
strong low-quality penalty
```

The current reward configuration gives speed slightly greater operational value than altitude while retaining image quality as the primary requirement.

The low-quality penalty strongly discourages operation below `Q = 0.65`.

Importantly, DDQN and PPO are not explicitly instructed to descend or slow down when quality decreases. They must discover useful control behavior through reward maximization.

---

## 7. Controllers

### 7.1 Fixed-Altitude Baseline

The fixed controller provides a conventional reference configuration.

Default test configuration:

```text
Altitude = 25 m
Speed    = 4 m/s
```

It does not adapt to image quality.

### 7.2 PID Controller

The PID controller provides a classical feedback-control baseline.

The controller responds to image-quality error and operates within the same altitude and speed limits used by the adaptive framework.

### 7.3 DDQN

Double Deep Q-Network is used for discrete reinforcement learning over the altitude-speed action space.

Training supports multiple random seeds for robustness analysis.

### 7.4 PPO

Proximal Policy Optimization provides a policy-gradient reinforcement learning comparison using the same environment and control objective.

---

## 8. Route Handling

Two route modes are implemented.

### Ping-Pong Mode

Used for RL training and long statistical evaluation:

```text
WP0 -> WP1 -> ... -> WPn
                    |
                    v
WP0 <- WP1 <- ... <- WPn
```

When the UAV reaches one endpoint, it reverses direction.

This allows long training runs without repeatedly restarting PX4 and Gazebo.

### Single-Mission Mode

Used for final held-out mission evaluation:

```text
WP0 -> WP1 -> ... -> WPn -> STOP
```

The UAV reaches the final waypoint and the mission terminates.

This allows meaningful comparison of mission completion time.

---

## 9. Episode Design

An RL episode contains:

```text
50 control steps
```

Episode boundaries are logical RL boundaries and do not necessarily require a physical reset of the simulated UAV.

The continuous route allows the aircraft to keep flying while the learning algorithm divides experience into fixed-length episodes.

This avoids unnecessary simulator restarts and supports efficient long-duration training.

---

## 10. Training Protocol

The intended final training protocol is:

```text
DDQN:
    3 independent seeds
    1000 episodes per seed
    50 steps per episode

PPO:
    3 independent seeds
    1000 episodes per seed
    50 steps per episode
```

Launch scripts:

```bash
bash scripts/train_ddqn_3seeds.sh
```

and:

```bash
bash scripts/train_ppo_3seeds.sh
```

Trained checkpoints are expected to be stored separately from the source code.

---

## 11. Statistical Controller Evaluation

The four controllers are compared under a common evaluation framework:

```text
Fixed
PID
DDQN
PPO
```

The intended full evaluation uses:

```text
200 episodes
50 steps per episode
```

The continuous ping-pong mission is used during this stage.

Evaluation metrics include image quality, altitude, speed, reward, and route behavior.

The evaluation scripts include:

```text
evaluation/run_controller_evaluation.py
evaluation/summarize_controller_results.py
evaluation/plot_controller_comparison.py
```

---

## 12. Held-Out QGC Mission Evaluation

A separate QGC mission should be created after controller development.

This mission must not be used during DDQN or PPO training.

Each controller then flies exactly the same held-out mission:

```text
Fixed
  |
PID
  |
DDQN
  |
PPO
```

Each run starts from equivalent simulation conditions.

The route is executed once:

```text
first waypoint -> final waypoint -> stop
```

The held-out evaluation records:

- mission completion time;
- LAR-IQA score over time;
- altitude over time;
- ground speed over time;
- commanded altitude;
- commanded speed;
- route progress;
- reward;
- environmental disturbance information.

The comparison script is:

```bash
bash scripts/run_heldout_mission_comparison.sh
```

Analysis is performed using:

```text
evaluation/analyze_heldout_mission.py
```

Generated comparisons include:

```text
Quality vs time
Altitude vs time
Speed vs time
Route progress vs time
Mission completion time
Mean image quality
Fraction of mission with Q >= 0.65
Mean flight speed
Quality-time trade-off
Quality-speed trade-off
```

---

## 13. Image Degradation Benchmark

The control experiment is complemented by an independent offline image degradation benchmark.

The purpose is to determine whether degradation in LAR-IQA quality is associated with degradation in downstream agricultural vision performance.

The benchmark follows:

```text
Clean agricultural images
          |
          v
Controlled degradation
          |
          +----------------+
          |                |
          v                v
       LAR-IQA        Vision models
                          |
                    +-----+-----+
                    |           |
                    v           v
                   YOLO        CNN
```

The benchmark includes controlled degradation generation, LAR-IQA scoring, YOLO evaluation, CNN evaluation, and analysis of the relationship between image quality and downstream task performance.

Relevant scripts are located under:

```text
evaluation/degradation/
```

The benchmark is intentionally independent of the RL reward.

This avoids directly training the flight controller against YOLO or CNN outputs and allows downstream task performance to serve as external validation of the image-quality-aware acquisition strategy.

---

## 14. Installation

### Requirements

The project was developed for a Linux/WSL2 environment with:

```text
Ubuntu / WSL2
ROS 2 Humble
PX4 SITL
Gazebo Classic
QGroundControl
Python 3.10
MAVSDK
PyTorch
OpenCV
```

Clone the repository and enter the project directory:

```bash
git clone <repository-url>
cd uav_iqa_ddqn
```

Create/activate the Python environment according to the provided setup scripts.

ROS 2 dependencies:

```bash
bash scripts/setup_ros_dependencies.sh
```

Python environment:

```bash
bash scripts/setup_python_env.sh
```

Alternatively, dependencies are documented in:

```text
requirements.txt
```

---

## 15. Running LAR-IQA

Source ROS 2 and activate the project environment:

```bash
source /opt/ros/humble/setup.bash
source ~/venvs/lar_iqa_wsl/bin/activate
```

Start the LAR-IQA ROS node using:

```bash
bash scripts/run_lar_iqa.sh
```

Verify the score topic:

```bash
ros2 topic echo /lar_iqa/score --once
```

A valid output should contain a scalar score, for example:

```text
data: 0.6530
```

---

## 16. Simulation Workflow

A typical simulation workflow is:

```text
1. Start PX4 SITL and Gazebo Classic.
2. Load the agricultural simulation world.
3. Start QGroundControl.
4. Upload/create the survey mission.
5. Start the ROS 2 image pipeline.
6. Start LAR-IQA.
7. Verify /lar_iqa/score.
8. Start the selected controller or training process.
9. Save controller logs.
10. Analyze the generated results.
```

Because PX4, Gazebo, QGroundControl, ROS 2, LAR-IQA, and the learning process may consume substantial resources, users should verify system memory and simulator stability before long training experiments.

---

## 17. Model Weights

Large trained model files are not intended to be committed directly to the Git source history.

The complete experimental framework requires the following external weights/checkpoints:

```text
LAR-IQA pretrained weights
YOLO trained weights
CNN trained weights
DDQN trained checkpoints
PPO trained checkpoints
```

Suggested local organization:

```text
models/
├── iqa/
│   └── <LAR-IQA pretrained checkpoint>
│
├── yolo/
│   └── <YOLO trained checkpoint>
│
├── cnn/
│   └── <CNN trained checkpoint>
│
└── rl/
    ├── ddqn/
    └── ppo/
```

Before running final experiments, update the corresponding configuration/checkpoint paths as required.

Model weights may be distributed separately using repository releases or an external research-data archive.

---

## 18. Reproducibility

For final experiments, record at minimum:

```text
controller
random seed
training episodes
steps per episode
Q target
reward weights
altitude limits
speed limits
simulation world
QGC mission
wind/disturbance configuration
model checkpoint
software environment
```

DDQN and PPO should be trained with multiple seeds.

Final controller comparisons should use identical environmental conditions whenever possible.

The held-out mission must remain unseen during RL training.

---

## 19. Experimental Outputs

Generated experimental results are written under the evaluation directories.

Examples include:

```text
evaluation/results/
evaluation/figures/
evaluation/degradation/results/
```

Final research results should include both statistical controller evaluation and held-out mission evaluation.

Representative metrics include:

```text
Mean image quality
Minimum image quality
Fraction Q >= 0.65
Fraction 0.65 <= Q <= 0.70
Mean altitude
Mean speed
Mission completion time
Mean reward
Cumulative reward
```

---

## 20. Current Repository Status

The simulation, control, reinforcement learning, degradation benchmarking, controller evaluation, and held-out mission evaluation pipelines are implemented.

The core Python modules and shell workflows have been syntax-checked.

Final experimental results depend on:

1. training the DDQN and PPO agents;
2. selecting final trained checkpoints;
3. providing trained YOLO and CNN weights;
4. running the complete degradation benchmark;
5. running the 200-episode controller evaluation; and
6. executing the held-out QGC mission comparison.

Therefore, this repository contains the research implementation framework, while trained weights and final experimental outputs may be distributed separately.

---

## 21. Research Workflow

The complete experimental workflow is:

```text
                Agricultural Simulation
                         |
                         v
              PX4 + Gazebo + QGC
                         |
                         v
                     ROS Camera
                         |
                         v
                      LAR-IQA
                         |
                         v
              Image Quality Signal
                         |
          +--------------+--------------+
          |              |              |
          v              v              v
        PID            DDQN            PPO
          |              |              |
          +--------------+--------------+
                         |
                         v
               Altitude + Speed Control
                         |
                         v
                  QGC Route Following
                         |
                         v
             Statistical Evaluation
                         |
                         v
              Held-Out QGC Mission

Independent validation:

Agricultural Images
        |
        v
Controlled Degradation
        |
        +------------+-------------+
        |            |             |
        v            v             v
     LAR-IQA        YOLO           CNN
        |            |             |
        +------------+-------------+
                     |
                     v
          Quality-Task Relationship
```

---

## 22. Citation

If you use this repository in academic work, please cite the associated publication once available.

A formal citation will be added after publication.

---

## 23. License

A project license should be selected before the repository is publicly released.

Third-party components, datasets, pretrained models, and software remain subject to their respective licenses.

---

## 24. Acknowledgements

This project builds upon open-source tools and research software including PX4, ROS 2, Gazebo, MAVSDK, QGroundControl, PyTorch, and the LAR-IQA image-quality assessment method.

Please consult the original projects and publications for their respective licensing and citation requirements.
