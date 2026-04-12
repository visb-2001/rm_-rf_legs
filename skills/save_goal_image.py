#!/usr/bin/env python3
"""
Skill that saves the robot's current camera frame as a reference image
for a named goal zone. Call this after navigating to the correct position
to teach the robot what "in position" looks like for a given skill.

Reference images are stored at ~/gordon/goals/<goal_name>/ref_N.png
and used by check_goal_zone to verify position before gated skills fire.
"""

import base64
import os
from pathlib import Path

from brain_client.skill_types import RobotState, RobotStateType, Skill, SkillResult

GOALS_DIR = os.path.expanduser("~/gordon/goals")


class SaveGoalImage(Skill):
    """
    Captures the current camera frame and stores it as a reference image
    for the named goal zone. Multiple captures build a richer reference set.
    """

    image = RobotState(RobotStateType.LAST_MAIN_CAMERA_IMAGE_B64)

    @property
    def name(self):
        return "save_goal_image"

    def guidelines(self):
        return (
            "Save the current camera view as a reference image for a named goal zone. "
            "Call this after navigating to the correct position for a skill (e.g. 'granola' or 'chips') "
            "to teach the robot what 'in position' looks like. "
            "Provide 'goal_name' matching the skill name (e.g. 'granola', 'chips'). "
            "Call 2-3 times from slightly different angles to build a robust reference set."
        )

    def execute(self, goal_name: str = ""):
        """
        Save current frame as a reference image for the named goal.

        Args:
            goal_name: Name of the goal zone, typically matching the skill name
                       (e.g. 'granola', 'chips').

        Returns:
            tuple: (result_message, SkillResult)
        """
        goal_name = goal_name.strip().lower()
        if not goal_name:
            return "No goal_name provided.", SkillResult.FAILURE

        if not self.image:
            return "No camera image available.", SkillResult.FAILURE

        goal_dir = os.path.join(GOALS_DIR, goal_name)
        os.makedirs(goal_dir, exist_ok=True)

        existing = [f for f in os.listdir(goal_dir) if f.startswith("ref_") and f.endswith(".png")]
        idx = len(existing)
        path = os.path.join(goal_dir, f"ref_{idx}.png")

        try:
            frame_bytes = base64.b64decode(self.image)
            with open(path, "wb") as fh:
                fh.write(frame_bytes)
        except Exception as e:
            self.logger.error(f"[SaveGoalImage] Failed to write image: {e}")
            return f"Failed to save image: {e}", SkillResult.FAILURE

        msg = f"Saved reference image {idx} for goal '{goal_name}'. {idx + 1} image(s) in zone."
        self.logger.info(f"[SaveGoalImage] {msg} → {path}")
        self._send_feedback(msg)
        return msg, SkillResult.SUCCESS

    def cancel(self):
        return "save_goal_image cancelled"
