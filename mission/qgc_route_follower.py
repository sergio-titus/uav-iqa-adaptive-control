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
    # ROUTE COMMAND
    # ========================================================

    def command(
        self,
        north_m,
        east_m,
    ):
        """
        Compute horizontal navigation command for the UAV's
        current local North/East position.

        Returns a dictionary containing:

            route_index
            route_direction
            turnaround_count
            route_complete
            distance_m
            unit_n
            unit_e
            yaw_deg
            target_north_m
            target_east_m
        """

        north_m = float(
            north_m
        )

        east_m = float(
            east_m
        )

        # ----------------------------------------------------
        # SINGLE MISSION ALREADY FINISHED
        # ----------------------------------------------------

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
                    int(
                        self.last_index
                    ),

                "route_direction":
                    1,

                "turnaround_count":
                    int(
                        self.turnaround_count
                    ),

                "route_complete":
                    True,

                "distance_m":
                    float(
                        distance
                    ),

                # Stop horizontal translation.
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
            }

        # ----------------------------------------------------
        # ADVANCE THROUGH ALREADY-REACHED WAYPOINTS
        # ----------------------------------------------------
        #
        # A loop is used because the vehicle may enter a large
        # acceptance sphere at speed and effectively satisfy
        # more than one very closely spaced waypoint.
        # ----------------------------------------------------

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

            # In single mode, reaching the final waypoint
            # completes the held-out mission.

            if (
                self.mode == "single"
                and
                self.route_index
                == self.last_index
            ):

                self.completed = True

                break

            self._advance_target()

        # ----------------------------------------------------
        # REFETCH TARGET AFTER POSSIBLE ADVANCE
        # ----------------------------------------------------

        target = (
            self.current_waypoint()
        )

        dn = (
            float(
                target["north_m"]
            )
            - north_m
        )

        de = (
            float(
                target["east_m"]
            )
            - east_m
        )

        distance = math.hypot(
            dn,
            de,
        )

        # ----------------------------------------------------
        # DIRECTION VECTOR
        # ----------------------------------------------------

        if distance > 1e-9:

            unit_n = (
                dn / distance
            )

            unit_e = (
                de / distance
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

        # ----------------------------------------------------
        # SINGLE MODE FINAL WAYPOINT
        # ----------------------------------------------------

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
                float(
                    distance
                ),

            "unit_n":
                float(
                    unit_n
                ),

            "unit_e":
                float(
                    unit_e
                ),

            "yaw_deg":
                float(
                    yaw_deg
                ),

            "target_north_m":
                float(
                    target["north_m"]
                ),

            "target_east_m":
                float(
                    target["east_m"]
                ),
        }
