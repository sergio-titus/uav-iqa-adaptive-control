#!/usr/bin/env python3

import asyncio
import math
import threading
import time
from pathlib import Path

import numpy as np
import rclpy
from rclpy.executors import MultiThreadedExecutor
import yaml

from rclpy.node import Node
from std_msgs.msg import Float32, Bool

from mavsdk import System
from mavsdk.offboard import (
    OffboardError,
    VelocityNedYaw,
)

from mission.qgc_route_follower import QGCRouteFollower
from rl.reward import compute_reward


ROOT = Path(__file__).resolve().parents[1]


# ============================================================
# UTILITIES
# ============================================================

def clamp(x, lo, hi):
    return max(lo, min(hi, x))


def decode_latlon(value):
    """
    MissionRaw latitude/longitude values are normally stored
    as degrees * 1e7.

    Ordinary degree values are also accepted.
    """

    value = float(value)

    if abs(value) > 180.0:
        value /= 1e7

    return value


def north_east_offset_m(
    lat0,
    lon0,
    lat1,
    lon1,
):
    """
    Convert a small latitude/longitude displacement to
    local North/East coordinates.

    This approximation is sufficient for the compact
    Gazebo survey environment.
    """

    earth_radius = 6378137.0

    lat0_r = math.radians(lat0)
    lat1_r = math.radians(lat1)

    dlat = lat1_r - lat0_r
    dlon = math.radians(lon1 - lon0)

    north = earth_radius * dlat

    east = (
        earth_radius
        * math.cos(
            (lat0_r + lat1_r) * 0.5
        )
        * dlon
    )

    return north, east


# ============================================================
# UAV RL ENVIRONMENT
# ============================================================

class UAVIQAEnv(Node):
    """
    Shared UAV environment for DDQN and PPO.

    The RL agent controls ONLY:

        - commanded altitude
        - commanded forward speed

    Horizontal navigation and yaw are generated from the
    QGroundControl survey route.

    ----------------------------------------------------------
    ACTION SPACE
    ----------------------------------------------------------

    Three altitude decisions:

        0 = descend
        1 = maintain altitude
        2 = ascend

    Three speed decisions:

        0 = decrease speed
        1 = maintain speed
        2 = increase speed

    Combined action space:

        3 x 3 = 9 discrete actions

    ----------------------------------------------------------
    IMPORTANT
    ----------------------------------------------------------

    There is NO explicit rule such as:

        low quality -> descend
        low quality -> slow down
        high quality -> ascend
        high quality -> accelerate

    DDQN and PPO must learn those relationships through
    interaction with the environment and the reward.
    """

    def __init__(
        self,
        config_path="configs/env.yaml",
        control_path="configs/control.yaml",
    ):

        super().__init__(
            "uav_iqa_env"
        )

        # ====================================================
        # ENVIRONMENT CONFIGURATION
        # ====================================================

        env_path = ROOT / config_path

        with open(
            env_path,
            "r",
        ) as f:

            cfg = yaml.safe_load(f)["env"]

        # ----------------------------------------------------
        # QUALITY
        # ----------------------------------------------------

        self.quality_topic = (
            cfg["quality_topic"]
        )

        self.quality_target = float(
            cfg["quality_target"]
        )

        self.quality_max_age_s = float(
            cfg["quality_max_age_s"]
        )

        # ----------------------------------------------------
        # ROS TOPICS
        # ----------------------------------------------------

        self.image_topic = (
            cfg.get(
                "image_topic",
                "/iris/gazebo_distorted_preview/image_raw",
            )
        )

        self.wind_speed_topic = (
            cfg["wind_speed_topic"]
        )

        self.wind_burst_topic = (
            cfg["wind_burst_topic"]
        )

        # ----------------------------------------------------
        # RL CONTROL PERIOD
        # ----------------------------------------------------

        self.step_dt = float(
            cfg["step_dt"]
        )

        # ----------------------------------------------------
        # ALTITUDE
        # ----------------------------------------------------

        alt_cfg = cfg["altitude"]

        self.min_alt = float(
            alt_cfg["min_m"]
        )

        self.max_alt = float(
            alt_cfg["max_m"]
        )

        self.start_alt = float(
            alt_cfg["start_m"]
        )

        self.alt_step = float(
            alt_cfg["step_m"]
        )

        # ----------------------------------------------------
        # SPEED
        # ----------------------------------------------------

        speed_cfg = cfg["speed"]

        self.min_speed = float(
            speed_cfg["min_mps"]
        )

        self.max_speed = float(
            speed_cfg["max_mps"]
        )

        self.start_speed = float(
            speed_cfg["start_mps"]
        )

        self.speed_step = float(
            speed_cfg["step_mps"]
        )

        # ----------------------------------------------------
        # NAVIGATION
        # ----------------------------------------------------

        nav_cfg = cfg["navigation"]

        self.wp_acceptance_m = float(
            nav_cfg[
                "waypoint_acceptance_m"
            ]
        )

        self.lookahead_m = float(
            nav_cfg["lookahead_m"]
        )

        self.heartbeat_hz = float(
            nav_cfg["heartbeat_hz"]
        )

        self.reverse_at_end = bool(
            nav_cfg.get(
                "reverse_at_end",
                True,
            )
        )

        # ----------------------------------------------------
        # MAVSDK
        # ----------------------------------------------------

        self.connect_url = (
            cfg["mavsdk"]["connect_url"]
        )

        # ----------------------------------------------------
        # ACTION SPACE
        # ----------------------------------------------------

        self.n_actions = int(
            cfg[
                "action_space"
            ]["n_actions"]
        )

        if self.n_actions != 9:

            raise ValueError(
                "UAVIQAEnv requires "
                "exactly 9 actions."
            )

        # ====================================================
        # CONTROL / REWARD CONFIGURATION
        # ====================================================

        control_cfg_path = (
            ROOT / control_path
        )

        with open(
            control_cfg_path,
            "r",
        ) as f:

            control_cfg = (
                yaml.safe_load(f)
            )

        quality_cfg = (
            control_cfg["quality"]
        )

        self.efficient_quality_upper = float(
            quality_cfg.get(
                "efficient_upper",
                0.55,
            )
        )

        reward_cfg = (
            control_cfg["reward"]
        )

        self.reward_quality_weight = float(
            reward_cfg["quality_weight"]
        )

        self.reward_low_quality_weight = float(
            reward_cfg[
                "low_quality_weight"
            ]
        )

        self.reward_altitude_weight = float(
            reward_cfg["altitude_weight"]
        )

        self.reward_speed_weight = float(
            reward_cfg["speed_weight"]
        )

        self.reward_action_change_weight = float(
            reward_cfg[
                "action_change_weight"
            ]
        )

        # ====================================================
        # LIVE QUALITY STATE
        # ====================================================

        self.quality = None
        self.quality_time = None

        # ====================================================
        # LIVE WIND STATE
        # ====================================================

        self.wind_mps = 0.0
        self.wind_burst = False

        # ====================================================
        # LIVE UAV STATE
        # ====================================================

        self.north_m = 0.0
        self.east_m = 0.0
        self.altitude_m = 0.0

        self.velocity_n_mps = 0.0
        self.velocity_e_mps = 0.0

        self.ground_speed_mps = 0.0

        self.latitude_deg = None
        self.longitude_deg = None

        self.armed = False
        self.in_air = False

        # ====================================================
        # COMMAND STATE
        # ====================================================

        self.commanded_altitude_m = (
            self.start_alt
        )

        self.commanded_speed_mps = (
            self.start_speed
        )

        self.previous_commanded_altitude_m = (
            self.commanded_altitude_m
        )

        self.previous_commanded_speed_mps = (
            self.commanded_speed_mps
        )

        # ====================================================
        # ROUTE STATE
        # ====================================================

        self.route = None
        self.route_waypoints = []

        # ====================================================
        # MAVSDK STATE
        # ====================================================

        self.connected = False
        self.offboard_started = False

        self._drone = None

        # Long-lived MAVSDK asyncio tasks owned by this
        # environment instance.
        self._telemetry_tasks = []
        self._navigation_heartbeat_task = None

        # ====================================================
        # ROS SUBSCRIBERS
        # ====================================================

        self.create_subscription(
            Float32,
            self.quality_topic,
            self._quality_callback,
            10,
        )

        self.create_subscription(
            Float32,
            self.wind_speed_topic,
            self._wind_callback,
            10,
        )

        self.create_subscription(
            Bool,
            self.wind_burst_topic,
            self._wind_burst_callback,
            10,
        )

        # ====================================================
        # CONTINUOUS ROS EXECUTOR
        # ====================================================
        #
        # ROS subscriptions must continue to be processed even
        # while the environment is waiting for MAVSDK and IQA,
        # or the next high-level control step.
        #
        # In particular, evaluation waits for the first fresh
        # IQA score before env.step() is called. Therefore
        # relying on spin_once() inside step() is insufficient.
        # ====================================================

        self._ros_executor = MultiThreadedExecutor(
            num_threads=2
        )

        self._ros_executor.add_node(
            self
        )

        self._ros_executor_thread = threading.Thread(
            target=self._ros_executor.spin,
            daemon=True,
            name="uav_iqa_ros_executor",
        )

        self._ros_executor_thread.start()

        print(
            "[ROS] continuous executor started"
        )

        # ====================================================
        # MAVSDK ASYNC LOOP
        # ====================================================

        self._loop = (
            asyncio.new_event_loop()
        )

        self._loop_thread = (
            threading.Thread(
                target=self._run_async_loop,
                daemon=True,
            )
        )

        self._loop_thread.start()

        # MAVSDK/grpc.aio must be created and used on
        # the same asyncio event loop.

        future = (
            asyncio.run_coroutine_threadsafe(
                self._initialize_vehicle(),
                self._loop,
            )
        )

        future.result(
            timeout=90.0
        )

        # ====================================================
        # OBSERVATION SPACE
        # ====================================================
        #
        # 0  quality
        # 1  quality error
        # 2  quality age
        # 3  altitude
        # 4  ground speed
        # 5  commanded altitude
        # 6  commanded speed
        # 7  wind speed
        # 8  wind burst
        # 9  route progress
        # 10 distance to current waypoint
        # ====================================================

        self.obs_dim = 11

        print()

        print(
            "========================================"
        )

        print(
            " UAV ADAPTIVE IQA ENVIRONMENT"
        )

        print(
            "========================================"
        )

        print(
            f"obs_dim     : {self.obs_dim}"
        )

        print(
            f"n_actions   : {self.n_actions}"
        )

        print(
            f"Q target    : "
            f"{self.quality_target}"
        )

        print(
            f"Altitude    : "
            f"{self.min_alt:.0f}-"
            f"{self.max_alt:.0f} m"
        )

        print(
            f"Speed       : "
            f"{self.min_speed:.0f}-"
            f"{self.max_speed:.0f} m/s"
        )

        print(
            "RL control   : altitude + speed"
        )

        print(
            "Navigation   : external QGC route"
        )

        print(
            "Route mode   : bidirectional"
        )

        print(
            "========================================"
        )

        print()

    # ========================================================
    # ROS CALLBACKS
    # ========================================================

    def _quality_callback(
        self,
        msg,
    ):

        self.quality = float(
            msg.data
        )

        self.quality_time = (
            time.monotonic()
        )

    def _wind_callback(
        self,
        msg,
    ):

        self.wind_mps = float(
            msg.data
        )

    def _wind_burst_callback(
        self,
        msg,
    ):

        self.wind_burst = bool(
            msg.data
        )

    # ========================================================
    # MAVSDK EVENT LOOP
    # ========================================================

    def _run_async_loop(self):

        asyncio.set_event_loop(
            self._loop
        )

        self._loop.run_forever()

    # ========================================================
    # VEHICLE INITIALIZATION
    # ========================================================

    async def _initialize_vehicle(
        self,
    ):

        self._drone = System()

        print(
            f"[MAVSDK] connecting: "
            f"{self.connect_url}"
        )

        await self._drone.connect(
            system_address=(
                self.connect_url
            )
        )

        async for state in (
            self._drone
            .core
            .connection_state()
        ):

            if state.is_connected:

                self.connected = True

                print(
                    "[MAVSDK] connected"
                )

                break

        # Start telemetry streams and retain their task
        # handles so they can be cancelled cleanly before
        # shutting down the MAVSDK asyncio loop.

        self._telemetry_tasks = [
            self._loop.create_task(
                self._telemetry_ned_task()
            ),
            self._loop.create_task(
                self._global_position_task()
            ),
            self._loop.create_task(
                self._armed_task()
            ),
            self._loop.create_task(
                self._in_air_task()
            ),
        ]

        # Give PX4 telemetry enough time to initialize.

        await asyncio.sleep(
            2.0
        )

        await self._download_qgc_route()

    # ========================================================
    # FLIGHT PREPARATION
    # ========================================================

    async def prepare_flight(
        self,
    ):
        """
        Arm -> takeoff -> Offboard.

        QGroundControl supplies route geometry only.

        The QGC mission must NOT be started manually.
        """

        if not self.connected:

            raise RuntimeError(
                "MAVSDK vehicle is "
                "not connected."
            )

        # ====================================================
        # INITIAL OPERATING STATE / AIRBORNE RESUME
        # ====================================================
        #
        # A new training seed may begin while the UAV is still
        # airborne from the previous seed.
        #
        # In that case PX4 may have fallen back to HOLD after
        # the previous Offboard heartbeat stopped.
        #
        # We must NOT call takeoff again and we must NOT wait
        # for the survey altitude before restarting Offboard,
        # because HOLD itself will not move the vehicle toward
        # the requested altitude.
        #
        # Correct sequence:
        #
        #   ground:
        #       arm -> takeoff -> Offboard -> survey altitude
        #
        #   already airborne:
        #       Offboard immediately -> survey altitude
        #
        # ====================================================

        already_airborne = (
            bool(
                getattr(
                    self,
                    "in_air",
                    False,
                )
            )
            or
            self.altitude_m > 2.0
        )

        # Every new training process starts from the same
        # requested survey operating point.

        self.commanded_altitude_m = float(
            self.start_alt
        )

        self.commanded_speed_mps = float(
            self.start_speed
        )

        self.previous_commanded_altitude_m = (
            self.commanded_altitude_m
        )

        self.previous_commanded_speed_mps = (
            self.commanded_speed_mps
        )

        # ====================================================
        # GROUND START
        # ====================================================

        if not already_airborne:

            print(
                "[PX4] vehicle is on ground"
            )

            if not self.armed:

                print(
                    "[PX4] arming..."
                )

                await (
                    self._drone
                    .action
                    .arm()
                )

            await (
                self._drone
                .action
                .set_takeoff_altitude(
                    self.start_alt
                )
            )

            print(
                f"[PX4] takeoff to "
                f"{self.start_alt:.1f} m..."
            )

            await (
                self._drone
                .action
                .takeoff()
            )

            # Wait only until safely airborne.
            #
            # We intentionally do NOT wait for the complete
            # survey altitude here. Offboard will perform the
            # final altitude tracking below.

            airborne_deadline = (
                time.monotonic()
                + 45.0
            )

            while (
                time.monotonic()
                < airborne_deadline
            ):

                if self.altitude_m >= 2.5:
                    break

                print(
                    f"[PX4] becoming airborne: "
                    f"{self.altitude_m:.1f} m",
                    end="\r",
                    flush=True,
                )

                await asyncio.sleep(
                    0.5
                )

            print()

            if self.altitude_m < 2.0:

                raise RuntimeError(
                    "Vehicle did not become "
                    "safely airborne."
                )

        # ====================================================
        # AIRBORNE RESUME
        # ====================================================

        else:

            print(
                f"[PX4] vehicle already airborne "
                f"at {self.altitude_m:.1f} m"
            )

            print(
                "[PX4] skipping arm/takeoff and "
                "resuming Offboard control"
            )

        # ====================================================
        # PRIME OFFBOARD SETPOINTS
        # ====================================================

        print(
            "[PX4] priming "
            "Offboard setpoints..."
        )

        for _ in range(20):

            await (
                self._send_navigation_setpoint()
            )

            await asyncio.sleep(
                0.1
            )

        # ====================================================
        # START / RESUME OFFBOARD
        # ====================================================

        print(
            "[PX4] starting Offboard..."
        )

        try:

            await (
                self._drone
                .offboard
                .start()
            )

        except OffboardError as exc:

            raise RuntimeError(
                f"Could not start "
                f"Offboard: {exc}"
            ) from exc

        self.offboard_started = True

        # Start exactly one continuous navigation heartbeat
        # for this environment instance.

        heartbeat_task = getattr(
            self,
            "_navigation_heartbeat_task",
            None,
        )

        if (
            heartbeat_task is None
            or heartbeat_task.done()
        ):

            self._navigation_heartbeat_task = (
                self._loop.create_task(
                    self._navigation_heartbeat()
                )
            )

        print(
            f"[PX4] Offboard ready | "
            f"target altitude="
            f"{self.commanded_altitude_m:.1f} m | "
            f"target speed="
            f"{self.commanded_speed_mps:.1f} m/s"
        )

        # ====================================================
        # ADJUST TO INITIAL SURVEY ALTITUDE
        # ====================================================
        #
        # This happens AFTER Offboard has started.
        #
        # Therefore an airborne vehicle in HOLD can now
        # actually move from its current altitude to start_alt.
        # ====================================================

        takeoff_tolerance_m = 1.0

        altitude_deadline = (
            time.monotonic()
            + 60.0
        )

        while (
            time.monotonic()
            < altitude_deadline
        ):

            altitude_error = abs(
                self.altitude_m
                - self.start_alt
            )

            if (
                altitude_error
                <= takeoff_tolerance_m
            ):
                break

            print(
                f"[PX4] adjusting altitude: "
                f"{self.altitude_m:.1f} / "
                f"{self.start_alt:.1f} m",
                end="\r",
                flush=True,
            )

            await asyncio.sleep(
                0.5
            )

        print()

        altitude_error = abs(
            self.altitude_m
            - self.start_alt
        )

        if (
            altitude_error
            > takeoff_tolerance_m
        ):

            raise RuntimeError(
                "Vehicle could not reach "
                "initial survey altitude after "
                "Offboard was started. "
                f"Current={self.altitude_m:.1f} m, "
                f"target={self.start_alt:.1f} m."
            )

        print(
            f"[PX4] initial altitude reached: "
            f"{self.altitude_m:.1f} m "
            f"(target={self.start_alt:.1f} m)"
        )

    # ========================================================
    # TELEMETRY
    # ========================================================

    async def _telemetry_ned_task(
        self,
    ):

        async for pv in (
            self._drone
            .telemetry
            .position_velocity_ned()
        ):

            self.north_m = float(
                pv.position.north_m
            )

            self.east_m = float(
                pv.position.east_m
            )

            self.altitude_m = float(
                -pv.position.down_m
            )

            self.velocity_n_mps = float(
                pv.velocity.north_m_s
            )

            self.velocity_e_mps = float(
                pv.velocity.east_m_s
            )

            self.ground_speed_mps = (
                math.hypot(
                    self.velocity_n_mps,
                    self.velocity_e_mps,
                )
            )

    async def _global_position_task(
        self,
    ):

        async for pos in (
            self._drone
            .telemetry
            .position()
        ):

            self.latitude_deg = float(
                pos.latitude_deg
            )

            self.longitude_deg = float(
                pos.longitude_deg
            )

    async def _armed_task(
        self,
    ):

        async for armed in (
            self._drone
            .telemetry
            .armed()
        ):

            self.armed = bool(
                armed
            )

    async def _in_air_task(
        self,
    ):

        async for in_air in (
            self._drone
            .telemetry
            .in_air()
        ):

            self.in_air = bool(
                in_air
            )

    # ========================================================
    # QGC MISSION DOWNLOAD
    # ========================================================

    async def _download_qgc_route(
        self,
    ):

        if (
            self.latitude_deg is None
            or
            self.longitude_deg is None
        ):

            raise RuntimeError(
                "Global position unavailable."
            )

        print(
            "[QGC] downloading mission..."
        )

        items = await (
            self._drone
            .mission_raw
            .download_mission()
        )

        anchor_lat = (
            self.latitude_deg
        )

        anchor_lon = (
            self.longitude_deg
        )

        anchor_n = (
            self.north_m
        )

        anchor_e = (
            self.east_m
        )

        route = []

        for item in items:

            # MAV_CMD_NAV_WAYPOINT = 16

            if int(item.command) != 16:
                continue

            lat = decode_latlon(
                item.x
            )

            lon = decode_latlon(
                item.y
            )

            dn, de = (
                north_east_offset_m(
                    anchor_lat,
                    anchor_lon,
                    lat,
                    lon,
                )
            )

            route.append(
                {
                    "seq":
                        int(item.seq),

                    "north_m":
                        anchor_n + dn,

                    "east_m":
                        anchor_e + de,
                }
            )

        if len(route) < 2:

            raise RuntimeError(
                "QGC mission must contain "
                "at least 2 NAV_WAYPOINT "
                "items."
            )

        self.route_waypoints = (
            route
        )

        # Bidirectional route:
        #
        # first -> last
        # last  -> first
        # first -> last
        # ...

        self.route = (
            QGCRouteFollower(
                route,
                acceptance_m=(
                    self.wp_acceptance_m
                ),
                lookahead_m=(
                    self.lookahead_m
                ),
                mode="pingpong",
            )
        )

        print(
            f"[QGC] route ready: "
            f"{len(route)} waypoints"
        )

        for i, wp in enumerate(
            route
        ):

            print(
                f"  {i:02d} "
                f"seq={wp['seq']:02d} "
                f"N={wp['north_m']:7.2f} "
                f"E={wp['east_m']:7.2f}"
            )

    # ========================================================
    # NAVIGATION HEARTBEAT
    # ========================================================

    async def _navigation_heartbeat(
        self,
    ):

        dt = (
            1.0
            / self.heartbeat_hz
        )

        while True:

            if self.offboard_started:

                try:

                    await (
                        self._send_navigation_setpoint()
                    )

                except Exception as exc:

                    self.get_logger().warn(
                        f"Navigation heartbeat: "
                        f"{exc}"
                    )

            await asyncio.sleep(
                dt
            )

    # ========================================================
    # NAVIGATION SETPOINT
    # ========================================================

    async def _send_navigation_setpoint(
        self,
    ):

        if self.route is None:
            return

        nav = (
            self.route.command(
                self.north_m,
                self.east_m,
            )
        )

        # ----------------------------------------------------
        # HORIZONTAL MOTION
        # ----------------------------------------------------

        vn = (
            nav["unit_n"]
            * self.commanded_speed_mps
        )

        ve = (
            nav["unit_e"]
            * self.commanded_speed_mps
        )

        # ----------------------------------------------------
        # VERTICAL MOTION
        # ----------------------------------------------------

        altitude_error = (
            self.commanded_altitude_m
            - self.altitude_m
        )

        # Internal vertical tracking controller.
        #
        # This is NOT the RL policy.
        #
        # RL selects the desired altitude.
        # This controller simply makes the UAV track that
        # selected altitude.

        vd = clamp(
            -0.8 * altitude_error,
            -2.0,
            2.0,
        )

        await (
            self._drone
            .offboard
            .set_velocity_ned(
                VelocityNedYaw(
                    float(vn),
                    float(ve),
                    float(vd),
                    float(
                        nav["yaw_deg"]
                    ),
                )
            )
        )

    # ========================================================
    # ACTION SPACE
    # ========================================================

    @staticmethod
    def decode_action(
        action,
    ):

        action = int(
            action
        )

        if (
            action < 0
            or action > 8
        ):

            raise ValueError(
                f"Invalid action: {action}"
            )

        alt_idx = (
            action // 3
        )

        speed_idx = (
            action % 3
        )

        return (
            alt_idx,
            speed_idx,
        )

    def _apply_action(
        self,
        action,
    ):

        alt_idx, speed_idx = (
            self.decode_action(
                action
            )
        )

        # ----------------------------------------------------
        # ALTITUDE
        # ----------------------------------------------------
        #
        # alt_idx:
        #
        # 0 -> -1 m
        # 1 ->  0 m
        # 2 -> +1 m
        # ----------------------------------------------------

        altitude_delta = (
            (alt_idx - 1)
            * self.alt_step
        )

        # ----------------------------------------------------
        # SPEED
        # ----------------------------------------------------
        #
        # speed_idx:
        #
        # 0 -> -1 m/s
        # 1 ->  0 m/s
        # 2 -> +1 m/s
        # ----------------------------------------------------

        speed_delta = (
            (speed_idx - 1)
            * self.speed_step
        )

        self.commanded_altitude_m = (
            clamp(
                self.commanded_altitude_m
                + altitude_delta,
                self.min_alt,
                self.max_alt,
            )
        )

        self.commanded_speed_mps = (
            clamp(
                self.commanded_speed_mps
                + speed_delta,
                self.min_speed,
                self.max_speed,
            )
        )

    # ========================================================
    # QUALITY STATE
    # ========================================================

    def quality_age_s(
        self,
    ):

        if self.quality_time is None:

            return float(
                "inf"
            )

        return (
            time.monotonic()
            - self.quality_time
        )

    def quality_is_fresh(
        self,
    ):

        return (
            self.quality is not None
            and
            self.quality_age_s()
            <= self.quality_max_age_s
        )

    # ========================================================
    # OBSERVATION
    # ========================================================

    def _observation(
        self,
    ):

        q = (
            self.quality
            if self.quality is not None
            else self.quality_target
        )

        quality_error = (
            self.quality_target
            - q
        )

        # ----------------------------------------------------
        # IQA AGE
        # ----------------------------------------------------

        age = (
            self.quality_age_s()
        )

        if not math.isfinite(
            age
        ):

            age = (
                self.quality_max_age_s
            )

        age_norm = clamp(
            age
            / self.quality_max_age_s,
            0.0,
            1.0,
        )

        # ----------------------------------------------------
        # ALTITUDE
        # ----------------------------------------------------

        alt_norm = (
            (
                self.altitude_m
                - self.min_alt
            )
            /
            (
                self.max_alt
                - self.min_alt
            )
        )

        # ----------------------------------------------------
        # ACTUAL SPEED
        # ----------------------------------------------------

        speed_norm = (
            (
                self.ground_speed_mps
                - self.min_speed
            )
            /
            (
                self.max_speed
                - self.min_speed
            )
        )

        # ----------------------------------------------------
        # COMMANDED ALTITUDE
        # ----------------------------------------------------

        cmd_alt_norm = (
            (
                self.commanded_altitude_m
                - self.min_alt
            )
            /
            (
                self.max_alt
                - self.min_alt
            )
        )

        # ----------------------------------------------------
        # COMMANDED SPEED
        # ----------------------------------------------------

        cmd_speed_norm = (
            (
                self.commanded_speed_mps
                - self.min_speed
            )
            /
            (
                self.max_speed
                - self.min_speed
            )
        )

        # ----------------------------------------------------
        # WIND
        # ----------------------------------------------------

        wind_norm = clamp(
            self.wind_mps / 20.0,
            0.0,
            1.0,
        )

        # ----------------------------------------------------
        # ROUTE
        # ----------------------------------------------------

        if self.route is None:

            route_progress = 0.0
            distance_norm = 1.0

        else:

            nav = (
                self.route.status(
                    self.north_m,
                    self.east_m,
                )
            )

            route_progress = (
                nav["route_index"]
                /
                max(
                    1,
                    len(
                        self.route_waypoints
                    ) - 1,
                )
            )

            distance_norm = clamp(
                nav["distance_m"]
                / 100.0,
                0.0,
                1.0,
            )

        # ----------------------------------------------------
        # FINAL OBSERVATION
        # ----------------------------------------------------

        obs = np.array(
            [
                # 0
                clamp(
                    q,
                    0.0,
                    1.0,
                ),

                # 1
                clamp(
                    quality_error,
                    -1.0,
                    1.0,
                ),

                # 2
                age_norm,

                # 3
                clamp(
                    alt_norm,
                    0.0,
                    1.0,
                ),

                # 4
                clamp(
                    speed_norm,
                    0.0,
                    1.0,
                ),

                # 5
                clamp(
                    cmd_alt_norm,
                    0.0,
                    1.0,
                ),

                # 6
                clamp(
                    cmd_speed_norm,
                    0.0,
                    1.0,
                ),

                # 7
                wind_norm,

                # 8
                (
                    1.0
                    if self.wind_burst
                    else 0.0
                ),

                # 9
                clamp(
                    route_progress,
                    0.0,
                    1.0,
                ),

                # 10
                distance_norm,
            ],
            dtype=np.float32,
        )

        return obs

    # ========================================================
    # RESET
    # ========================================================

    def reset(self):
        """
        Begin a new RL episode.

        Episode boundaries are learning/statistical boundaries
        only.

        The physical UAV continues flying from its current:
            - position
            - route waypoint
            - route direction
            - commanded altitude
            - commanded speed

        This avoids artificial resets every 50 RL steps.
        """

        # Keep the QGC ping-pong route continuous.
        #
        # QGCRouteFollower.reset() with its default
        # physical_reset=False preserves index/direction.
        if self.route is not None:
            self.route.reset(
                physical_reset=False
            )

        self.previous_commanded_altitude_m = (
            self.commanded_altitude_m
        )

        self.previous_commanded_speed_mps = (
            self.commanded_speed_mps
        )

        return self._observation()
    # ========================================================
    # RL STEP
    # ========================================================

    def step(
        self,
        action,
    ):

        # ----------------------------------------------------
        # SAVE PREVIOUS COMMAND
        # ----------------------------------------------------

        previous_altitude_command = (
            self.commanded_altitude_m
        )

        previous_speed_command = (
            self.commanded_speed_mps
        )

        # ----------------------------------------------------
        # QUALITY TIMESTAMP BEFORE ACTION
        # ----------------------------------------------------

        quality_time_before_action = (
            self.quality_time
        )

        # ----------------------------------------------------
        # APPLY RL ACTION
        # ----------------------------------------------------

        self._apply_action(
            action
        )

        # ----------------------------------------------------
        # WAIT ONE HIGH-LEVEL CONTROL INTERVAL
        # ----------------------------------------------------

        time.sleep(
            self.step_dt
        )

        # ----------------------------------------------------
        # WAIT FOR A NEW IQA MEASUREMENT
        # ----------------------------------------------------
        #
        # The reward for action_t should use a quality score
        # received after the action has had time to affect the
        # UAV physical state and resulting camera image.
        #
        # We therefore require the quality timestamp to be newer
        # than the timestamp observed before the action.
        #
        # If no newer score arrives before the timeout, execution
        # continues using the latest available score so training
        # cannot deadlock permanently.
        # ----------------------------------------------------

        fresh_quality_deadline = (
            time.monotonic()
            + self.quality_max_age_s
        )

        while (
            time.monotonic()
            < fresh_quality_deadline
        ):

            new_quality_received = (
                self.quality_time is not None
                and
                (
                    quality_time_before_action
                    is None
                    or
                    self.quality_time
                    > quality_time_before_action
                )
            )

            if (
                new_quality_received
                and
                self.quality_is_fresh()
            ):
                break

            time.sleep(
                0.05
            )

        # ----------------------------------------------------
        # OBSERVATION AFTER ACTION
        # ----------------------------------------------------

        obs = (
            self._observation()
        )

        # ----------------------------------------------------
        # QUALITY
        # ----------------------------------------------------

        q = (
            self.quality
            if self.quality is not None
            else self.quality_target
        )

        # ----------------------------------------------------
        # NORMALIZED ACTUAL ALTITUDE
        # ----------------------------------------------------

        altitude_norm = clamp(
            (
                self.altitude_m
                - self.min_alt
            )
            /
            (
                self.max_alt
                - self.min_alt
            ),
            0.0,
            1.0,
        )

        # ----------------------------------------------------
        # NORMALIZED ACTUAL SPEED
        # ----------------------------------------------------

        speed_norm = clamp(
            (
                self.ground_speed_mps
                - self.min_speed
            )
            /
            (
                self.max_speed
                - self.min_speed
            ),
            0.0,
            1.0,
        )

        # ----------------------------------------------------
        # COMMAND CHANGE
        # ----------------------------------------------------

        altitude_command_change = (
            abs(
                self.commanded_altitude_m
                - previous_altitude_command
            )
            /
            max(
                self.alt_step,
                1e-6,
            )
        )

        speed_command_change = (
            abs(
                self.commanded_speed_mps
                - previous_speed_command
            )
            /
            max(
                self.speed_step,
                1e-6,
            )
        )

        action_change = (
            altitude_command_change
            + speed_command_change
        ) / 2.0

        # ----------------------------------------------------
        # REWARD
        # ----------------------------------------------------
        #
        # QUALITY IS THE PRIMARY OBJECTIVE.
        #
        # Higher altitude and higher speed are rewarded because:
        #
        #   altitude -> greater area coverage
        #   speed    -> shorter mission duration
        #
        # However, quality below the configured target receives a strong penalty.
        #
        # There is NO explicit rule connecting Q to an action.
        # ----------------------------------------------------

        reward = compute_reward(
            quality=q,

            quality_target=(
                self.quality_target
            ),

            altitude_norm=(
                altitude_norm
            ),

            speed_norm=(
                speed_norm
            ),

            action_change=(
                action_change
            ),

            quality_weight=(
                self.reward_quality_weight
            ),

            low_quality_weight=(
                self.reward_low_quality_weight
            ),

            altitude_weight=(
                self.reward_altitude_weight
            ),

            speed_weight=(
                self.reward_speed_weight
            ),

            action_change_weight=(
                self.reward_action_change_weight
            ),
        )

        self.previous_commanded_altitude_m = (
            self.commanded_altitude_m
        )

        self.previous_commanded_speed_mps = (
            self.commanded_speed_mps
        )

        # ----------------------------------------------------
        # TERMINATION
        # ----------------------------------------------------
        #
        # Episode length is controlled by the trainer.
        #
        # Current configuration:
        #
        #     50 steps per episode
        #
        # Reaching the end of the route does NOT terminate
        # the episode because the route reverses continuously.
        # ----------------------------------------------------

        done = False

        # ----------------------------------------------------
        # INFO
        # ----------------------------------------------------

        info = {

            "quality":
                float(q),

            "quality_target":
                float(
                    self.quality_target
                ),

            "quality_error":
                float(
                    self.quality_target
                    - q
                ),

            "quality_acceptable":
                bool(
                    q
                    >= self.quality_target
                ),

            "quality_efficient_region":
                bool(
                    self.quality_target
                    <= q
                    <= self.efficient_quality_upper
                ),

            "quality_age_s":
                float(
                    self.quality_age_s()
                ),

            "quality_fresh":
                bool(
                    self.quality_is_fresh()
                ),

            "altitude_m":
                float(
                    self.altitude_m
                ),

            "altitude_norm":
                float(
                    altitude_norm
                ),

            "ground_speed_mps":
                float(
                    self.ground_speed_mps
                ),

            "speed_norm":
                float(
                    speed_norm
                ),

            "commanded_altitude_m":
                float(
                    self.commanded_altitude_m
                ),

            "commanded_speed_mps":
                float(
                    self.commanded_speed_mps
                ),

            "action":
                int(
                    action
                ),

            "action_change":
                float(
                    action_change
                ),

            "wind_mps":
                float(
                    self.wind_mps
                ),

            "wind_burst":
                bool(
                    self.wind_burst
                ),
        }

        # ----------------------------------------------------
        # ROUTE INFORMATION
        # ----------------------------------------------------

        if self.route is not None:

            nav = (
                self.route.status(
                    self.north_m,
                    self.east_m,
                )
            )

            info["route_index"] = int(
                nav["route_index"]
            )

            info["route_direction"] = int(
                nav["route_direction"]
            )

            info["turnaround_count"] = int(
                nav["turnaround_count"]
            )

            info[
                "distance_to_waypoint_m"
            ] = float(
                nav["distance_m"]
            )

        return (
            obs,
            float(reward),
            done,
            info,
        )

    # ========================================================
    # PUBLIC FLIGHT START
    # ========================================================

    def start_flight(
        self,
    ):

        future = (
            asyncio.run_coroutine_threadsafe(
                self.prepare_flight(),
                self._loop,
            )
        )

        future.result(
            timeout=90.0
        )



    # ========================================================
    # CLEAN MAVSDK TASK SHUTDOWN
    # ========================================================

    async def _shutdown_mavsdk_tasks(
        self,
    ):
        """
        Cancel this environment's long-lived MAVSDK tasks.

        Do not land, disarm, or intentionally stop Offboard.
        The vehicle may remain airborne for the next training
        process to reconnect and resume control.
        """

        tasks = []

        heartbeat = getattr(
            self,
            "_navigation_heartbeat_task",
            None,
        )

        if (
            heartbeat is not None
            and not heartbeat.done()
        ):
            tasks.append(
                heartbeat
            )

        for task in getattr(
            self,
            "_telemetry_tasks",
            [],
        ):
            if (
                task is not None
                and not task.done()
            ):
                tasks.append(
                    task
                )

        if not tasks:
            return

        print(
            f"[MAVSDK] cancelling "
            f"{len(tasks)} async task(s)..."
        )

        for task in tasks:
            task.cancel()

        await asyncio.gather(
            *tasks,
            return_exceptions=True,
        )

        self._telemetry_tasks = []
        self._navigation_heartbeat_task = None

        print(
            "[MAVSDK] async tasks stopped"
        )

    # ========================================================
    # CLEAN SHUTDOWN
    # ========================================================

    def destroy_node(
        self,
    ):

        print(
            "[ROS] stopping continuous executor..."
        )

        # ----------------------------------------------------
        # Stop ROS executor
        # ----------------------------------------------------

        try:

            if hasattr(
                self,
                "_ros_executor",
            ):

                self._ros_executor.shutdown(
                    timeout_sec=2.0,
                )

        except Exception as exc:

            print(
                f"[ROS] executor shutdown warning: "
                f"{exc}"
            )

        # ----------------------------------------------------
        # Join ROS executor thread
        # ----------------------------------------------------

        try:

            if (
                hasattr(
                    self,
                    "_ros_executor_thread",
                )
                and
                self._ros_executor_thread.is_alive()
            ):

                self._ros_executor_thread.join(
                    timeout=2.0
                )

        except Exception as exc:

            print(
                f"[ROS] executor thread warning: "
                f"{exc}"
            )

        # ----------------------------------------------------
        # Cancel MAVSDK tasks cleanly
        # ----------------------------------------------------

        try:

            if (
                hasattr(
                    self,
                    "_loop",
                )
                and
                self._loop.is_running()
            ):

                future = (
                    asyncio.run_coroutine_threadsafe(
                        self._shutdown_mavsdk_tasks(),
                        self._loop,
                    )
                )

                future.result(
                    timeout=5.0
                )

        except Exception as exc:

            print(
                f"[MAVSDK] task cleanup warning: "
                f"{exc}"
            )

        # ----------------------------------------------------
        # Stop MAVSDK asyncio loop
        # ----------------------------------------------------

        try:

            if (
                hasattr(
                    self,
                    "_loop",
                )
                and
                self._loop.is_running()
            ):

                self._loop.call_soon_threadsafe(
                    self._loop.stop
                )

        except Exception as exc:

            print(
                f"[MAVSDK] async loop stop warning: "
                f"{exc}"
            )

        # ----------------------------------------------------
        # Join MAVSDK loop thread
        # ----------------------------------------------------

        try:

            if (
                hasattr(
                    self,
                    "_loop_thread",
                )
                and
                self._loop_thread.is_alive()
            ):

                self._loop_thread.join(
                    timeout=2.0
                )

        except Exception as exc:

            print(
                f"[MAVSDK] loop thread warning: "
                f"{exc}"
            )

        # ----------------------------------------------------
        # Base ROS node cleanup
        # ----------------------------------------------------

        try:

            super().destroy_node()

        except Exception as exc:

            print(
                f"[ROS] node destroy warning: "
                f"{exc}"
            )


# ============================================================
# STANDALONE TEST
# ============================================================

if __name__ == "__main__":

    rclpy.init()

    env = UAVIQAEnv()

    print(
        "Environment initialized."
    )

    print(
        "Initial observation:",
        env.reset(),
    )

    env.destroy_node()

    if rclpy.ok():

        rclpy.shutdown()
