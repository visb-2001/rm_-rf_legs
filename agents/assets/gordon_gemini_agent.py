from typing import List, Optional
from brain_client.agent_types import Agent


class GordonGeminiAgent(Agent):
    """
    Gordon — Gemini Live variant.

    Uses the GeminiLiveInput device instead of the cloud agent loop.
    The full conversation + action pipeline runs inside the Gemini Live
    session: audio in → stereo + EEF camera → Gemini reasoning → audio
    out + tool dispatch (navigation / ACT policy).

    Select this agent from the training manager UI to activate it.
    The original GordonAgent (OpenAI Realtime + Innate cloud) is unchanged.
    """

    @property
    def id(self) -> str:
        return "gordon_gemini_agent"

    @property
    def display_name(self) -> str:
        return "Gordon (Gemini Live)"

    def get_inputs(self) -> List[str]:
        # Activates GeminiLiveInput — handles mic, cameras, speech out, tool calls
        return ["gemini_live"]

    def get_skills(self) -> List[str]:
        # Skill catalog for the cloud agent fallback path.
        # In normal operation (Gemini Live active) these are dispatched
        # directly from GeminiLiveInput, not via the cloud agent.
        return [
            "innate-os/navigate_to_position",
            "innate-os/navigate_with_vision",
            "act_policy",
        ]

    def uses_gaze(self) -> bool:
        return True

    def get_prompt(self) -> Optional[str]:
        # No cloud agent prompt — Gemini Live owns the full conversation loop.
        # If the gemini_live input fails to start, the cloud agent will be idle.
        return None
