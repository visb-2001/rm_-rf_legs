import math
from nav2_simple_commander.robot_navigator import TaskResult
from brain_client.skill_types import Skill, SkillResult

# ── Hardcoded waypoints ────────────────────────────────────────────────────────
# To record a waypoint:
#   1. Drive the robot to the desired spot
#   2. Run:  ros2 run tf2_ros tf2_echo map base_link
#   3. Copy Translation [x, y] and the RPY yaw (last value, in radians) here
# ──────────────────────────────────────────────────────────────────────────────
WAYPOINTS = {
    "home":    {"x": 0.0,  "y": 0.0,  "theta": 0.0},
    # "counter": {"x": 2.47, "y": 1.03, "theta": 1.57},
    # "door":    {"x": 4.10, "y": 0.50, "theta": 0.0},
}


class GoToWaypoint(Skill):
    """Navigate the robot to a named hardcoded map waypoint."""

    @property
    def name(self):
        return "go_to_waypoint"

    def guidelines(self):
        available = ", ".join(f'"{k}"' for k in WAYPOINTS)
        return (
            f"Navigate the robot to a named map waypoint. "
            f"Available waypoints: {available}. "
            "Pass the waypoint name as the 'waypoint' argument."
        )

    def execute(self, waypoint: str):
        if waypoint not in WAYPOINTS:
            available = list(WAYPOINTS.keys())
            return f"Unknown waypoint '{waypoint}'. Available: {available}", SkillResult.FAILURE

        target = WAYPOINTS[waypoint]
        x, y, theta = target["x"], target["y"], target["theta"]

        self._send_feedback(f"Navigating to waypoint '{waypoint}' ({x:.2f}, {y:.2f}, {math.degrees(theta):.1f}°)")

        # Import here to reuse the same Nav2Controller logic
        from skills.navigate_to_position import Nav2Controller

        controller = Nav2Controller(self.logger, self)
        result = controller.go_to_position(x=x, y=y, theta=theta, local_frame=False)

        if result == TaskResult.CANCELED:
            return f"Navigation to '{waypoint}' was cancelled", SkillResult.CANCELLED
        elif result == TaskResult.SUCCEEDED:
            return f"Arrived at waypoint '{waypoint}' ({x:.2f}, {y:.2f})", SkillResult.SUCCESS
        else:
            return f"Failed to reach waypoint '{waypoint}'", SkillResult.FAILURE

    def cancel(self):
        return "Cancelled"
