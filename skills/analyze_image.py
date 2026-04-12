#!/usr/bin/env python3
"""
Skill that analyzes the robot's current main camera image using Gemini vision.

Takes an optional natural-language question/prompt. Defaults to a general
scene description if no prompt is provided.
"""

from pathlib import Path

from google import genai
from google.genai import types

from brain_client.skill_types import RobotState, RobotStateType, Skill, SkillResult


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


class AnalyzeImage(Skill):
    """
    Captures the current main camera image and answers a question about it
    using Gemini vision. If no question is given, returns a general scene
    description.
    """

    image = RobotState(RobotStateType.LAST_MAIN_CAMERA_IMAGE_B64)

    def __init__(self, logger):
        super().__init__(logger)
        self._cancelled = False
        env_vars = _load_env_file(Path(__file__).parent / ".env.scan")
        api_key = env_vars.get("GEMINI_API_KEY", "")
        self.gemini_client = None
        if api_key and api_key != "your_gemini_api_key_here":
            self.gemini_client = genai.Client(api_key=api_key)
            self.logger.info("[AnalyzeImage] Gemini configured")
        else:
            self.logger.warning("[AnalyzeImage] GEMINI_API_KEY not set in .env.scan")

    @property
    def name(self):
        return "analyze_image"

    def guidelines(self):
        return (
            "Use to analyze or describe what the robot's main camera currently sees. "
            "Optionally provide a 'prompt' parameter with a specific question "
            "(e.g. 'Is the path ahead clear?', 'What color is the object in front of me?'). "
            "If no prompt is given, returns a general description of the scene."
        )

    def execute(self, prompt: str = None):
        """
        Analyze the current camera image with Gemini.

        Args:
            prompt: Optional question or instruction about the image.
                    Defaults to a general scene description request.

        Returns:
            tuple: (result_message, SkillResult)
        """
        if not self.gemini_client:
            return "Gemini API key not configured — add GEMINI_API_KEY to skills/.env.scan", SkillResult.FAILURE

        if not self.image:
            return "No camera image available", SkillResult.FAILURE

        question = prompt or "Describe what you see in this image in 2-3 concise sentences."
        self._send_feedback(f"Analyzing image: {question}")

        try:
            response = self.gemini_client.models.generate_content(
                model="gemini-2.0-flash",
                contents=[
                    types.Part.from_bytes(
                        data=__import__("base64").b64decode(self.image),
                        mime_type="image/jpeg",
                    ),
                    question,
                ],
            )
            answer = response.text.strip()
        except Exception as e:
            self.logger.error(f"[AnalyzeImage] Gemini error: {e}")
            return f"Image analysis failed: {e}", SkillResult.FAILURE

        self.logger.info(f"[AnalyzeImage] Result: {answer}")
        self._send_feedback(answer)
        return answer, SkillResult.SUCCESS

    def cancel(self):
        self._cancelled = True
        return "analyze_image cancelled"
