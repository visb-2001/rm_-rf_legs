#!/usr/bin/env python3
"""
Skill that checks whether the robot is in the correct position zone to execute
a named skill. Compares the current camera view against saved reference images
using Gemini vision.

Returns a plain-English verdict so the LLM can decide whether to proceed.
Reference images are loaded from ~/gordon/goals/<goal_name>/ref_N.png.
"""

import base64
import json
import os
import re
from pathlib import Path

from google import genai
from google.genai import types

from brain_client.skill_types import RobotState, RobotStateType, Skill, SkillResult

GOALS_DIR = os.path.expanduser("~/gordon/goals")
_ZONE_CONFIDENCE_THRESHOLD = 0.7

_ZONE_CHECK_PROMPT = (
    "You are checking whether a robot is in the correct position to execute a skill.\n\n"
    "The first {n} image(s) are reference images captured when the robot was correctly "
    "positioned for this skill. The LAST image is the robot's current camera view.\n\n"
    "Compare the current view against ALL reference images. Consider: relative positions "
    "of key objects, viewing angle, distance, and overall scene layout.\n\n"
    "Is the robot currently in an acceptable zone to execute the skill?\n\n"
    "Respond ONLY with valid JSON, no markdown:\n"
    '{{"in_zone": true/false, "confidence": 0.0-1.0, "reasoning": "<one sentence>"}}'
)


def _load_env_file(env_path: Path) -> dict:
    env_vars = {}
    if env_path.exists():
        with open(env_path) as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    key, value = line.split("=", 1)
                    env_vars[key.strip()] = value.strip()
    return env_vars


class CheckGoalZone(Skill):
    """
    Loads saved reference images for a goal zone and uses Gemini to compare
    them against the current camera view. Reports whether the robot is in
    the correct position to fire the named skill.
    """

    image = RobotState(RobotStateType.LAST_MAIN_CAMERA_IMAGE_B64)

    def __init__(self, logger):
        super().__init__(logger)
        # Try innate-os root .env first, then skills/.env.scan fallback
        env_vars = _load_env_file(Path(__file__).parent.parent / ".env")
        if not env_vars.get("GEMINI_API_KEY"):
            env_vars = _load_env_file(Path(__file__).parent / ".env.scan")
        api_key = env_vars.get("GEMINI_API_KEY", "")
        self.gemini_client = None
        if api_key:
            self.gemini_client = genai.Client(api_key=api_key)
            self.logger.info("[CheckGoalZone] Gemini configured")
        else:
            self.logger.warning("[CheckGoalZone] GEMINI_API_KEY not found")

    @property
    def name(self):
        return "check_goal_zone"

    def guidelines(self):
        return (
            "Check whether the robot is in the correct position zone to execute a named skill. "
            "Compares the current camera view against saved reference images for the goal. "
            "Provide 'goal_name' matching the skill you want to execute (e.g. 'granola', 'chips'). "
            "Returns whether the robot is in position and a confidence score. "
            "You MUST call save_goal_image first if no references exist for this goal."
        )

    def execute(self, goal_name: str = ""):
        """
        Check if current position matches the saved reference zone.

        Args:
            goal_name: The goal zone to check against (e.g. 'granola', 'chips').

        Returns:
            tuple: (result_message, SkillResult)
        """
        goal_name = goal_name.strip().lower()
        if not goal_name:
            return "No goal_name provided.", SkillResult.FAILURE

        if not self.gemini_client:
            return "Gemini API key not configured.", SkillResult.FAILURE

        goal_dir = os.path.join(GOALS_DIR, goal_name)

        if not os.path.isdir(goal_dir):
            msg = (
                f"No reference images saved for '{goal_name}'. "
                "Call save_goal_image first to capture the correct position."
            )
            self._send_feedback(msg)
            return msg, SkillResult.FAILURE

        ref_files = sorted(
            f for f in os.listdir(goal_dir) if f.startswith("ref_") and f.endswith(".png")
        )
        if not ref_files:
            msg = (
                f"No reference images found for '{goal_name}'. "
                "Call save_goal_image to capture the correct position."
            )
            self._send_feedback(msg)
            return msg, SkillResult.FAILURE

        if not self.image:
            return "No camera image available.", SkillResult.FAILURE

        # Build multi-image Gemini request: references first, then current frame
        contents = []
        for fname in ref_files:
            ref_path = os.path.join(goal_dir, fname)
            try:
                with open(ref_path, "rb") as fh:
                    contents.append(types.Part.from_bytes(data=fh.read(), mime_type="image/jpeg"))
            except Exception as e:
                self.logger.warning(f"[CheckGoalZone] Couldn't load {ref_path}: {e}")

        try:
            current_bytes = base64.b64decode(self.image)
            contents.append(types.Part.from_bytes(data=current_bytes, mime_type="image/jpeg"))
        except Exception as e:
            return f"Failed to decode current frame: {e}", SkillResult.FAILURE

        contents.append(_ZONE_CHECK_PROMPT.format(n=len(ref_files)))

        try:
            response = self.gemini_client.models.generate_content(
                model="gemini-2.0-flash",
                contents=contents,
            )
            raw = re.sub(r"^```[a-z]*\n?", "", response.text.strip()).rstrip("` \n")
            result = json.loads(raw)
        except Exception as e:
            self.logger.error(f"[CheckGoalZone] Gemini error: {e}")
            return f"Zone check failed: {e}", SkillResult.FAILURE

        in_zone = result.get("in_zone", False)
        confidence = result.get("confidence", 0.0)
        reasoning = result.get("reasoning", "")

        self.logger.info(
            f"[CheckGoalZone] '{goal_name}': in_zone={in_zone} confidence={confidence:.2f} — {reasoning}"
        )

        if in_zone and confidence >= _ZONE_CONFIDENCE_THRESHOLD:
            msg = f"In zone for '{goal_name}'. Confidence {confidence:.0%}. {reasoning}"
            self._send_feedback(msg)
            return msg, SkillResult.SUCCESS
        else:
            msg = (
                f"Not in zone for '{goal_name}'. Confidence {confidence:.0%}. {reasoning} "
                "Navigate closer and try again."
            )
            self._send_feedback(msg)
            return msg, SkillResult.FAILURE

    def cancel(self):
        return "check_goal_zone cancelled"
