#!/usr/bin/env python3
"""Run a local learned skill. Usage: python3 scripts/run_chips.py [skill_name]"""

import argparse
import json
import signal
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image

from brain_messages.action import ExecuteSkill

MAX_FRAMES = 5
DEFAULT_DURATION = 25.0  # fallback if not in metadata


class SkillCaller(Node):
    def __init__(self, skill_name: str, save_dir: str):
        super().__init__("skill_caller")
        self._skill_id = f"local/{skill_name}"
        self._skill_name = skill_name
        self._save_dir = Path(save_dir)
        self._client = ActionClient(self, ExecuteSkill, "execute_skill")
        self._goal_handle = None
        self._done = False
        self._success = False

        # Frame capture — interval spread evenly across expected duration
        self._bridge = CvBridge()
        self._frame_buffer = []
        self._last_capture_time = 0.0
        self._capturing = False
        duration = self._read_duration(skill_name)
        self._capture_interval = duration / (MAX_FRAMES - 1)

        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.create_subscription(Image, "/mars/main_camera/left/image_raw", self._on_image, qos)

    @staticmethod
    def _read_duration(skill_name: str) -> float:
        import os
        metadata_path = os.path.expanduser(f"~/skills/{skill_name}/metadata.json")
        try:
            with open(metadata_path) as f:
                meta = json.load(f)
            return float(meta.get("execution", {}).get("duration", DEFAULT_DURATION))
        except Exception:
            return DEFAULT_DURATION

    def run(self):
        self.get_logger().info("Waiting for execute_skill server...")
        if not self._client.wait_for_server(timeout_sec=10.0):
            self.get_logger().error("execute_skill action server not available")
            self._done = True
            return

        goal = ExecuteSkill.Goal()
        goal.skill_type = self._skill_id
        goal.inputs = json.dumps({})
        self.get_logger().info(f"Calling {self._skill_id}...")
        f = self._client.send_goal_async(goal, feedback_callback=self._on_feedback)
        f.add_done_callback(self._on_goal_accepted)

    def cancel(self):
        if self._goal_handle is not None:
            print("\nCancelling skill...")
            self._goal_handle.cancel_goal_async()
        self._capturing = False
        self._done = True

    def _on_image(self, msg: Image):
        if not self._capturing:
            return
        if len(self._frame_buffer) >= MAX_FRAMES:
            return
        now = time.monotonic()
        if now - self._last_capture_time < self._capture_interval:
            return
        try:
            frame = self._bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
            self._frame_buffer.append(frame)
            self._last_capture_time = now
            print(f"  [capture] frame {len(self._frame_buffer)}/{MAX_FRAMES}")
        except Exception as e:
            self.get_logger().warn(f"Frame capture failed: {e}")

    def _on_feedback(self, feedback_msg):
        fb = feedback_msg.feedback.feedback
        if fb:
            print(f"  {fb}")

    def _on_goal_accepted(self, future):
        gh = future.result()
        if not gh.accepted:
            print("Goal rejected")
            self._done = True
            return
        self._goal_handle = gh
        self._capturing = True
        self._last_capture_time = time.monotonic()  # capture first frame immediately
        gh.get_result_async().add_done_callback(self._on_result)

    def _on_result(self, future):
        self._capturing = False
        r = future.result().result
        print(f"  [{r.success_type}] {r.message}")
        self._success = r.success_type == "success"
        self._save_strip()
        self._done = True

    def _save_strip(self):
        if not self._frame_buffer:
            print("  No frames captured.")
            return

        # Resize all frames to the same height before stitching
        target_h = 224
        resized = []
        for f in self._frame_buffer:
            h, w = f.shape[:2]
            new_w = int(w * target_h / h)
            resized.append(cv2.resize(f, (new_w, target_h)))

        strip = np.concatenate(resized, axis=1)

        self._save_dir.mkdir(parents=True, exist_ok=True)
        out_path = self._save_dir / f"{self._skill_name}.jpg"
        cv2.imwrite(str(out_path), strip)
        print(f"  Saved {len(self._frame_buffer)}-frame strip → {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Run a local learned skill")
    parser.add_argument("skill", nargs="?", default="chips", help="Skill name (default: chips)")
    parser.add_argument("--save-dir", default="/tmp/rollouts", help="Directory to save frame strips")
    args = parser.parse_args()

    rclpy.init()
    node = SkillCaller(args.skill, args.save_dir)
    node.run()

    signal.signal(signal.SIGINT, lambda *_: node.cancel())

    while rclpy.ok() and not node._done:
        rclpy.spin_once(node, timeout_sec=0.1)

    success = node._success
    node.destroy_node()
    rclpy.shutdown()
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
