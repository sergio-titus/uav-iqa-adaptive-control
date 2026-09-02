#!/usr/bin/env python3

import math


# ============================================================
# HELPERS
# ============================================================

def clamp(x, lo, hi):
    return max(lo, min(hi, x))


def distance_2d(
    n0,
    e0,
    n1,
    e1,
):
    """
    Euclidean distance in the local NED horizontal plane.
    """

    dn = float(n1) - float(n0)
    de = float(e1) - float(e0)

    return math.hypot(
        dn,
        de,
    )


def heading_deg(
    dn,
    de,
):
    """
    Convert North/East direction vector to yaw in degrees.

    0 deg   = North
    90 deg  = East
    180 deg = South
    -90 deg = West
    """

    if (
        abs(dn) < 1e-12
        and
        abs(de) < 1e-12
    ):
        return 0.0

    return math.degrees(
        math.atan2(
            de,
            dn,
        )
    )


# ============================================================
# QGC ROUTE FOLLOWER
# ============================================================

class QGCRouteFollower:
    """
    Follow waypoint geometry downloaded from QGroundControl.

    The route follower does NOT control altitude or speed.

    It only determines:
        - current target waypoint
        - horizontal travel direction
        - yaw
        - route progression

    Two route modes are supported.

    ----------------------------------------------------------
    PINGPONG MODE
    ----------------------------------------------------------

        WP0 -> WP1 -> ... -> WPn
                         |
                         v
        WP0 <- WP1 <- ... <- WPn

    At each endpoint the route reverses.

    Used for:
        - DDQN training
        - PPO training
        - long statistical controller evaluation

    ----------------------------------------------------------
    SINGLE MODE
    ----------------------------------------------------------

        WP0 -> WP1 -> ... -> WPn -> STOP

    The route never reverses.

    Used for:
        - held-out QGC mission evaluation
        - mission completion-time comparison

    ----------------------------------------------------------
    WAYPOINT FORMAT
    ----------------------------------------------------------

    waypoints must be a list of dictionaries containing:

        {
            "north_m": float,
            "east_m": float,
            ...
        }

    Additional keys such as "seq" are preserved but not
    required by this class.
    """

    VALID_MODES = {
        "pingpong",
        "single",
    }

    def __init__(
        self,
        waypoints,
        acceptance_m=3.0,
        lookahead_m=6.0,
        mode="pingpong",
        reverse_at_end=None,
    ):

        if len(waypoints) < 2:

            raise ValueError(
                "QGCRouteFollower requires at least "
                "two waypoints."
            )

        self.waypoints = list(
            waypoints
        )

        self.acceptance_m = float(
            acceptance_m
        )

        self.lookahead_m = float(
            lookahead_m
        )

        # ----------------------------------------------------
        # BACKWARD COMPATIBILITY
        # ----------------------------------------------------
        #
        # Older environment code may still construct:
        #
        # QGCRouteFollower(..., reverse_at_end=True)
        #
        # Keep supporting it while the repository is cleaned.
        # ----------------------------------------------------

        if reverse_at_end is not None:

            mode = (
                "pingpong"
                if bool(reverse_at_end)
                else "single"
            )

        mode = str(
            mode
        ).strip().lower()

        if mode not in self.VALID_MODES:

            raise ValueError(
                f"Invalid route mode '{mode}'. "
                f"Expected one of: "
                f"{sorted(self.VALID_MODES)}"
            )

        self.mode = mode

        # Compatibility property used by some older scripts.
        self.reverse_at_end = (
            self.mode == "pingpong"
        )

        self.num_waypoints = len(
            self.waypoints
        )

        self.last_index = (
            self.num_waypoints - 1
        )

        # ====================================================
        # ROUTE STATE
        # ====================================================

        # Start by targeting waypoint 0.
        self.route_index = 0

        # +1 = first -> last
        # -1 = last -> first
        self.direction = 1

        self.turnaround_count = 0

        self.completed = False

        # Previous horizontal direction. Used when the UAV is
        # essentially sitting on the target waypoint.
        self._last_unit_n = 1.0
        self._last_unit_e = 0.0
        self._last_yaw_deg = 0.0

    # ========================================================
    # RESET
    # ========================================================

    def reset(
        self,
        physical_reset=True,
    ):
        """
        Reset route state.

        physical_reset=True
            Begin again from the first waypoint.

        physical_reset=False
            Keep current waypoint and direction.

        The second form is useful when a 50-step RL episode
        ends but the physical UAV must continue flying without
        jumping back to the beginning of the QGC mission.
        """

        if physical_reset:

            self.route_index = 0
            self.direction = 1
            self.turnaround_count = 0
            self.completed = False

            self._last_unit_n = 1.0
            self._last_unit_e = 0.0
            self._last_yaw_deg = 0.0

        return self.state()

    # ========================================================
    # MODE
    # ========================================================

    def set_mode(
        self,
        mode,
    ):
        """
        Change route mode explicitly.

        Recommended:
            set_mode("pingpong")
            set_mode("single")
        """

        mode = str(
            mode
        ).strip().lower()

        if mode not in self.VALID_MODES:

            raise ValueError(
                f"Invalid route mode '{mode}'."
            )

        self.mode = mode

        self.reverse_at_end = (
            mode == "pingpong"
        )

        # Entering single mode must not inherit an already
        # completed state from a previous run.
        self.completed = False

    # ========================================================
    # STATE
    # ========================================================

    def state(self):

        return {
            "route_index":
                int(
                    self.route_index
                ),

            "route_direction":
                int(
                    self.direction
                ),

            "turnaround_count":
                int(
                    self.turnaround_count
                ),

            "route_complete":
                bool(
                    self.completed
                ),

            "route_mode":
                self.mode,
        }

    # ========================================================
    # INTERNAL WAYPOINT ADVANCE
    # ========================================================

    def _advance_target(self):
        """
        Advance route state after the current waypoint is
        reached.
        """

        # ----------------------------------------------------
        # SINGLE MISSION
        # ----------------------------------------------------

        if self.mode == "single":

            if self.route_index >= self.last_index:

                self.route_index = (
                    self.last_index
                )

                self.direction = 1
                self.completed = True

                return

            self.route_index += 1

            return

        # ----------------------------------------------------
        # PING-PONG MISSION
        # ----------------------------------------------------

        if self.direction > 0:

            # Forward: first -> last

            if self.route_index >= self.last_index:

                # We reached the final waypoint.
                # Reverse direction and target the previous WP.

                self.direction = -1

                self.turnaround_count += 1

                self.route_index = max(
                    0,
                    self.last_index - 1,
                )

            else:

                self.route_index += 1

        else:

            # Reverse: last -> first

            if self.route_index <= 0:

                # We reached the first waypoint.
                # Reverse again and target the next WP.

                self.direction = 1

                self.turnaround_count += 1

                self.route_index = min(
                    self.last_index,
                    1,
                )

            else:

                self.route_index -= 1

    # ========================================================
    # CURRENT TARGET
    # ========================================================

    def current_waypoint(self):

        return self.waypoints[
            self.route_index
        ]
    # ========================================================
    # READ-ONLY ROUTE STATUS
    # ========================================================

    def status(
        self,
        north_m,
        east_m,
    ):
        """
        Return current route state without advancing or
        modifying the route follower.

        Use this method for RL observations, logging and
        diagnostics.

        Only command() should advance route state.
        """

        north_m = float(north_m)
        east_m = float(east_m)

        target = self.current_waypoint()

        distance = distance_2d(
            north_m,
            east_m,
            float(target["north_m"]),
            float(target["east_m"]),
        )

        return {
            "route_index":
                int(self.route_index),

            "route_direction":
                int(self.direction),

            "turnaround_count":
                int(self.turnaround_count),

            "route_complete":
                bool(self.completed),

            "distance_m":
                float(distance),

            "target_north_m":
                float(target["north_m"]),

            "target_east_m":
                float(target["east_m"]),
        }
    # ========================================================
    # ROUTE COMMAND
    # ========================================================

    def command(
        self,
        north_m,
        east_m,
    ):
        """
        Compute horizontal guidance while tracking the active
        QGC line segment.

        The QGC mission defines the horizontal XY geometry.
        Controllers/RL remain responsible only for desired
        altitude and forward speed.

        Guidance method:
            1. identify active waypoint segment;
            2. project UAV position onto that segment;
            3. place a look-ahead point along the segment;
            4. steer toward the look-ahead point;
            5. advance to the next segment only when the
               current waypoint is reached.

        This provides cross-track correction and prevents the
        vehicle from simply chasing waypoint points.
        """

        north_m = float(north_m)
        east_m = float(east_m)

        # ====================================================
        # COMPLETED SINGLE MISSION
        # ====================================================

        if (
            self.mode == "single"
            and self.completed
        ):

            target = self.waypoints[
                self.last_index
            ]

            distance = distance_2d(
                north_m,
                east_m,
                target["north_m"],
                target["east_m"],
            )

            return {
                "route_index":
                    int(self.last_index),

                "route_direction":
                    1,

                "turnaround_count":
                    int(
                        self.turnaround_count
                    ),

                "route_complete":
                    True,

                "distance_m":
                    float(distance),

                "unit_n":
                    0.0,

                "unit_e":
                    0.0,

                "yaw_deg":
                    float(
                        self._last_yaw_deg
                    ),

                "target_north_m":
                    float(
                        target["north_m"]
                    ),

                "target_east_m":
                    float(
                        target["east_m"]
                    ),

                "guidance_north_m":
                    float(
                        target["north_m"]
                    ),

                "guidance_east_m":
                    float(
                        target["east_m"]
                    ),

                "cross_track_error_m":
                    0.0,

                "segment_progress":
                    1.0,
            }

        # ====================================================
        # ADVANCE REACHED WAYPOINTS
        # ====================================================

        max_advances = (
            self.num_waypoints + 2
        )

        for _ in range(
            max_advances
        ):

            target = (
                self.current_waypoint()
            )

            distance = distance_2d(
                north_m,
                east_m,
                target["north_m"],
                target["east_m"],
            )

            if (
                distance
                > self.acceptance_m
            ):
                break

            # Final waypoint in single mission.
            if (
                self.mode == "single"
                and
                self.route_index
                == self.last_index
            ):

                self.completed = True
                break

            self._advance_target()

        # ====================================================
        # TARGET WAYPOINT
        # ====================================================

        target_index = int(
            self.route_index
        )

        target = self.waypoints[
            target_index
        ]

        target_n = float(
            target["north_m"]
        )

        target_e = float(
            target["east_m"]
        )

        distance = distance_2d(
            north_m,
            east_m,
            target_n,
            target_e,
        )

        # ====================================================
        # DETERMINE ACTIVE SEGMENT START
        # ====================================================

        if self.direction > 0:

            # Forward:
            # previous waypoint -> target waypoint

            start_index = max(
                0,
                target_index - 1,
            )

        else:

            # Reverse:
            # higher-index waypoint -> target waypoint

            start_index = min(
                self.last_index,
                target_index + 1,
            )

        segment_start = (
            self.waypoints[
                start_index
            ]
        )

        start_n = float(
            segment_start["north_m"]
        )

        start_e = float(
            segment_start["east_m"]
        )

        # Directed segment:
        # start -> current target

        seg_n = (
            target_n
            - start_n
        )

        seg_e = (
            target_e
            - start_e
        )

        seg_length = math.hypot(
            seg_n,
            seg_e,
        )

        # ====================================================
        # DEGENERATE SEGMENT
        # ====================================================

        if seg_length < 1e-9:

            dn = (
                target_n
                - north_m
            )

            de = (
                target_e
                - east_m
            )

            d = math.hypot(
                dn,
                de,
            )

            if d > 1e-9:

                unit_n = (
                    dn / d
                )

                unit_e = (
                    de / d
                )

                yaw_deg = heading_deg(
                    unit_n,
                    unit_e,
                )

            else:

                unit_n = (
                    self._last_unit_n
                )

                unit_e = (
                    self._last_unit_e
                )

                yaw_deg = (
                    self._last_yaw_deg
                )

            return {
                "route_index":
                    int(
                        self.route_index
                    ),

                "route_direction":
                    int(
                        self.direction
                    ),

                "turnaround_count":
                    int(
                        self.turnaround_count
                    ),

                "route_complete":
                    bool(
                        self.completed
                    ),

                "distance_m":
                    float(distance),

                "unit_n":
                    float(unit_n),

                "unit_e":
                    float(unit_e),

                "yaw_deg":
                    float(yaw_deg),

                "target_north_m":
                    target_n,

                "target_east_m":
                    target_e,

                "guidance_north_m":
                    target_n,

                "guidance_east_m":
                    target_e,

                "cross_track_error_m":
                    float(distance),

                "segment_progress":
                    0.0,
            }

        # ====================================================
        # PROJECT UAV ONTO ACTIVE QGC LINE SEGMENT
        # ====================================================

        rel_n = (
            north_m
            - start_n
        )

        rel_e = (
            east_m
            - start_e
        )

        seg_length_sq = (
            seg_length
            * seg_length
        )

        projection_raw = (
            (
                rel_n * seg_n
                +
                rel_e * seg_e
            )
            /
            seg_length_sq
        )

        projection = max(
            0.0,
            min(
                1.0,
                projection_raw,
            ),
        )

        projected_n = (
            start_n
            + projection * seg_n
        )

        projected_e = (
            start_e
            + projection * seg_e
        )

        # Cross-track distance to desired survey line.
        cross_n = (
            projected_n
            - north_m
        )

        cross_e = (
            projected_e
            - east_m
        )

        cross_track_error = (
            math.hypot(
                cross_n,
                cross_e,
            )
        )

        # ====================================================
        # LOOK-AHEAD POINT ON THE QGC SEGMENT
        # ====================================================

        lookahead_fraction = (
            self.lookahead_m
            / seg_length
        )

        guidance_progress = min(
            1.0,
            projection
            + lookahead_fraction,
        )

        guidance_n = (
            start_n
            + guidance_progress
            * seg_n
        )

        guidance_e = (
            start_e
            + guidance_progress
            * seg_e
        )

        # ====================================================
        # STEER TOWARD LOOK-AHEAD POINT
        # ====================================================

        guide_dn = (
            guidance_n
            - north_m
        )

        guide_de = (
            guidance_e
            - east_m
        )

        guide_distance = math.hypot(
            guide_dn,
            guide_de,
        )

        if guide_distance > 1e-9:

            unit_n = (
                guide_dn
                / guide_distance
            )

            unit_e = (
                guide_de
                / guide_distance
            )

            yaw_deg = heading_deg(
                unit_n,
                unit_e,
            )

            self._last_unit_n = (
                unit_n
            )

            self._last_unit_e = (
                unit_e
            )

            self._last_yaw_deg = (
                yaw_deg
            )

        else:

            unit_n = (
                self._last_unit_n
            )

            unit_e = (
                self._last_unit_e
            )

            yaw_deg = (
                self._last_yaw_deg
            )

        # ====================================================
        # SINGLE-MISSION STOP
        # ====================================================

        if (
            self.mode == "single"
            and self.completed
        ):

            unit_n = 0.0
            unit_e = 0.0

        return {
            "route_index":
                int(
                    self.route_index
                ),

            "route_direction":
                int(
                    self.direction
                ),

            "turnaround_count":
                int(
                    self.turnaround_count
                ),

            "route_complete":
                bool(
                    self.completed
                ),

            "distance_m":
                float(distance),

            "unit_n":
                float(unit_n),

            "unit_e":
                float(unit_e),

            "yaw_deg":
                float(yaw_deg),

            "target_north_m":
                float(target_n),

            "target_east_m":
                float(target_e),

            "guidance_north_m":
                float(guidance_n),

            "guidance_east_m":
                float(guidance_e),

            "cross_track_error_m":
                float(
                    cross_track_error
                ),

            "segment_progress":
                float(
                    projection
                ),
        }

