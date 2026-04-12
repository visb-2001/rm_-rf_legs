#!/usr/bin/env python3
"""
Call a skill directly via the ROS2 execute_skill action server.

Usage (inside the container, after sourcing ROS2):
    python3 scripts/call_skill.py innate-os/navigate_to_position '{"x": 1.0, "y": 0.5}'
    python3 scripts/call_skill.py innate-os/act_policy '{"task": "pick up the cup", "object_name": "cup"}'
    python3 scripts/call_skill.py innate-os/arm_zero_position '{}'

Skill IDs:
    innate-os/<name>   built-in skills from the skills/ directory
    local/<name>       user skills from ~/skills/
"""

import argparse
import json
import sys

import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node

from brain_messages.action import ExecuteSkill


class SkillCaller(Node):
    def __init__(self):
        super().__init__("skill_caller")
        self._client = ActionClient(self, ExecuteSkill, "execute_skill")
        self._done = False
        self._success = False

    def call_skill(self, skill_id: str, inputs: dict) -> bool:
        self.get_logger().info(f"Waiting for execute_skill action server...")
        if not self._client.wait_for_server(timeout_sec=10.0):
            self.get_logger().error("execute_skill action server not available")
            return False

        goal = ExecuteSkill.Goal()
        goal.skill_type = skill_id
        goal.inputs = json.dumps(inputs)

        self.get_logger().info(f"Calling skill: {skill_id}  inputs: {inputs}")
        send_future = self._client.send_goal_async(goal, feedback_callback=self._on_feedback)
        send_future.add_done_callback(self._on_goal_accepted)
        return True

    def _on_feedback(self, feedback_msg):
        fb = feedback_msg.feedback
        if fb.feedback:
            print(f"  [feedback] {fb.feedback}")

    def _on_goal_accepted(self, future):
        goal_handle = future.result()
        if not goal_handle.accepted:
            self.get_logger().error("Goal rejected by action server")
            self._done = True
            return
        result_future = goal_handle.get_result_async()
        result_future.add_done_callback(self._on_result)

    def _on_result(self, future):
        result = future.result().result
        status = result.success_type
        msg = result.message
        if status == "success":
            print(f"  [result] SUCCESS: {msg}")
            self._success = True
        else:
            print(f"  [result] {status.upper()}: {msg}")
        self._done = True


def main():
    parser = argparse.ArgumentParser(description="Call a robot skill via ROS2 action")
    parser.add_argument("skill_id", help='Skill ID, e.g. "innate-os/act_policy"')
    parser.add_argument(
        "inputs",
        nargs="?",
        default="{}",
        help='JSON-encoded inputs dict, e.g. \'{"task": "pick up the cup"}\'',
    )
    args = parser.parse_args()

    try:
        inputs = json.loads(args.inputs)
    except json.JSONDecodeError as e:
        print(f"Error: inputs is not valid JSON: {e}", file=sys.stderr)
        sys.exit(1)

    rclpy.init()
    node = SkillCaller()

    if not node.call_skill(args.skill_id, inputs):
        node.destroy_node()
        rclpy.shutdown()
        sys.exit(1)

    while rclpy.ok() and not node._done:
        rclpy.spin_once(node, timeout_sec=0.1)

    success = node._success
    node.destroy_node()
    rclpy.shutdown()
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
