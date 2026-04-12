from brain_client.agent_types import Agent
from typing import List

class MyNavAgent(Agent):
    @property
    def id(self) -> str:
        return "my_nav_agent"

    @property
    def display_name(self) -> str:
        return "Navigation Test Agent"

    def get_skills(self) -> List[str]:
        # Reference the name property you defined in your Skill class
        return ["move_to_detected_object"] 

    def get_prompt(self) -> str:
        return """You are a navigation testing robot. 
        When I ask you to move to a detected object, use your `move_to_detected_object` skill. 
        If I don't provide coordinates, ask me for the X and Y pixel coordinates first."""
