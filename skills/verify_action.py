#!/usr/bin/env python3
"""
Verify that a robot skill completed successfully by inspecting
the policy rollout strip saved after each skill execution.

The strip is a contact sheet of frames captured during the action.
Gemini looks at the final frame(s) and answers whether the goal was achieved.
"""

import json
import os
import base64
import subprocess
from pathlib import Path

from google import genai
from google.genai import types as genai_types
from brain_client.skill_types import Skill, SkillResult, RobotState, RobotStateType

MARS_ROS_SETUP = os.environ.get("MARS_ROS_SETUP", "~/innate-os/ros2_ws/install/setup.bash")


# Maps skill name → what success looks like
_SUCCESS_CRITERIA = {
    "chips":   "Did we move the chips/nachos inside the paper to-go box? Answer yes or no.",
    "granola": "Were we able to move the spoon of granola crumbles inside the paper to-go box? Answer yes or no, if the spoon is moved.",
}

# Primary skills root — can be overridden via env var for local/external skill dirs
_SKILLS_ROOT = Path(os.environ.get("SKILLS_ROOT", Path(__file__).parent))


class VerifyAction(Skill):
    """
    Reads the policy rollout strip saved by a skill and asks Gemini
    whether the action succeeded (e.g. food is in the to-go box).
    """

    # Fallback: use live camera if no strip is found
    image = RobotState(RobotStateType.LAST_MAIN_CAMERA_IMAGE_B64)

    def __init__(self, logger):
        super().__init__(logger)
        api_key = os.environ.get("GEMINI_API_KEY", "")
        if not api_key:
            # Try loading from the project .env
            env_path = _SKILLS_ROOT.parent / "gordon" / ".env"
            if env_path.exists():
                for line in env_path.read_text().splitlines():
                    if line.startswith("GEMINI_API_KEY="):
                        api_key = line.split("=", 1)[1].strip()
                        break
        if api_key:
            self._client = genai.Client(api_key=api_key)
        else:
            self._client = None
            self.logger.warning("[VerifyAction] GEMINI_API_KEY not set — verification unavailable")

    @property
    def name(self):
        return "verify_action"

    def guidelines(self):
        return (
            "Call this after running 'chips' or 'granola' to verify the action succeeded. "
            "Pass skill_name='chips' or skill_name='granola'. "
            "Returns a yes/no verdict with a brief explanation."
        )

    def _fire_head_emotion(self, emotion: str) -> None:
        """Trigger head_emotion skill non-blocking via subprocess."""
        params = json.dumps({"emotion": emotion}).replace('"', '\\"')
        cmd = (
            f"source {MARS_ROS_SETUP} 2>/dev/null && "
            f"ros2 action send_goal /execute_skill brain_messages/action/ExecuteSkill "
            f"\"{{skill_type: 'head_emotion', inputs: '{params}'}}\""
        )
        try:
            subprocess.Popen(
                cmd, shell=True, executable="/bin/bash",
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
        except Exception as exc:
            self.logger.warning(f"[VerifyAction] head_emotion failed: {exc}")

    def execute(self, skill_name: str = "", question: str = ""):
        """
        Args:
            skill_name: 'chips' or 'granola' — used to find the rollout strip and pick the right question.
            question:   Optional override question for Gemini. If omitted, uses the default for skill_name.
        """
        if not self._client:
            return "Gemini not configured — cannot verify.", SkillResult.FAILURE

        # Resolve question
        if not question:
            question = _SUCCESS_CRITERIA.get(skill_name)
            if not question:
                return f"Unknown skill '{skill_name}'. Pass skill_name='chips' or 'granola'.", SkillResult.FAILURE

        # Try to load the rollout strip for this skill
        image_bytes = self._load_strip(skill_name)
        source = f"{skill_name} rollout strip"

        if image_bytes is None:
            # Fall back to live camera frame
            self.logger.warning("[VerifyAction] No strip found — using live camera frame")
            if not self.image:
                return "No rollout image and no camera frame available.", SkillResult.FAILURE
            image_bytes = base64.b64decode(self.image)
            source = "live camera"

        self.logger.info(f"[VerifyAction] Sending {source} to Gemini: {question}")
        self._send_feedback(f"Checking if {skill_name} succeeded...")

        try:
            response = self._client.models.generate_content(
                model="gemini-2.5-flash-lite",
                contents=[
                    genai_types.Part.from_bytes(data=image_bytes, mime_type="image/jpeg"),
                    question,
                ],
            )
            verdict = response.text.strip()
            self.logger.info(f"[VerifyAction] Gemini verdict: {verdict}")
            self._send_feedback(verdict)

            success = verdict.lower().startswith("yes")
            self._fire_head_emotion("proud" if success else "angry")
            return verdict, SkillResult.SUCCESS if success else SkillResult.FAILURE

        except Exception as exc:
            self.logger.error(f"[VerifyAction] Gemini error: {exc}")
            return f"Vision check failed: {exc}", SkillResult.FAILURE

    def _load_strip(self, skill_name: str):
        """Load the rollout strip JPEG for the given skill. Returns bytes or None."""
        # Try both spelling variants (policy vs pollicy — there's a typo in the folder name)
        candidates = [
            _SKILLS_ROOT / skill_name / "policy_rollout"  / "strip.jpg",
            _SKILLS_ROOT / skill_name / "pollicy_rollout" / "strip.jpg",
        ]
        for path in candidates:
            if path.exists():
                self.logger.info(f"[VerifyAction] Loading strip from {path}")
                return path.read_bytes()
        return None

    def cancel(self):
        pass
