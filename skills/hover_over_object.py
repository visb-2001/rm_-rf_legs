#!/usr/bin/env python3
"""
Hover Over Object Skill - Use Gemini to identify an object in the camera view,
then move the arm to hover above it.
"""

import os
import json
import math
import numpy as np
import rclpy
from rclpy.wait_for_message import wait_for_message
from sensor_msgs.msg import Image, CameraInfo

import google.generativeai as genai

from brain_client.skill_types import (
    Skill, SkillResult, Interface, InterfaceType, RobotState, RobotStateType,
)

HOVER_HEIGHT = 0.10  # meters above the object before gripping
CAMERA_FRAME = "camera_optical_frame"
BASE_FRAME = "base_link"


class HoverOverObject(Skill):
    """Use Gemini vision to find a named object and hover the arm above it."""

    manipulation = Interface(InterfaceType.MANIPULATION)
    image = RobotState(RobotStateType.LAST_MAIN_CAMERA_IMAGE_B64)

    def __init__(self, logger):
        super().__init__(logger)
        self._cancelled = False
        genai.configure(api_key=os.environ["GEMINI_API_KEY"])
        self._gemini = genai.GenerativeModel("gemini-2.5-flash-lite")

    @property
    def name(self):
        return "hover_over_object"

    def guidelines(self):
        return (
            "Identify a named object in the camera view using Gemini vision, "
            "then move the arm to hover directly above it ready for gripping. "
            "Use before calling the gripper."
        )

    def execute(self, object_name: str, hover_height: float = HOVER_HEIGHT):
        """
        Args:
            object_name: Name of the object to find (e.g. "can", "onion", "bottle")
            hover_height: How high above the object to hover in meters (default 10cm)
        """
        self._cancelled = False

        if self.manipulation is None:
            return "Manipulation interface not available", SkillResult.FAILURE
        if not self.image:
            return "No camera image available", SkillResult.FAILURE

        # --- Step 1: Ask Gemini where the object is ---
        self._send_feedback(f"Looking for {object_name}...")
        pixel = self._find_object_with_gemini(object_name)
        if pixel is None:
            return f"Could not find {object_name} in camera view", SkillResult.FAILURE

        cx, cy = pixel
        self.logger.info(f"Gemini found {object_name} at pixel ({cx}, {cy})")
        self._send_feedback(f"Found {object_name} at pixel ({cx}, {cy})")

        if self._cancelled:
            return "Cancelled", SkillResult.CANCELLED

        # --- Step 2: Get depth at that pixel ---
        depth_m = self._get_depth_at_pixel(cx, cy)
        if depth_m is None or depth_m <= 0.0:
            return "Could not get depth for object", SkillResult.FAILURE
        self.logger.info(f"Depth at object: {depth_m:.3f}m")

        if self._cancelled:
            return "Cancelled", SkillResult.CANCELLED

        # --- Step 3: Back-project pixel to 3D in camera frame ---
        camera_info = self._get_camera_info()
        if camera_info is None:
            return "Could not get camera intrinsics", SkillResult.FAILURE

        fx, fy, ppx, ppy = camera_info
        x_cam = (cx - ppx) * depth_m / fx
        y_cam = (cy - ppy) * depth_m / fy
        z_cam = depth_m

        # --- Step 4: Transform camera frame → base_link via TF ---
        pos_base = self._transform_to_base(x_cam, y_cam, z_cam)
        if pos_base is None:
            return "Could not transform to base frame", SkillResult.FAILURE

        x, y, z = pos_base
        self.logger.info(f"Object in base_link frame: ({x:.3f}, {y:.3f}, {z:.3f})")
        self._send_feedback(f"Moving arm to hover above {object_name}")

        # --- Step 5: Move arm to hover position ---
        success = self.manipulation.move_to_cartesian_pose(
            x=x,
            y=y,
            z=z + hover_height,
            pitch=math.pi / 2,  # arm pointing straight down
            duration=3,
            blocking=True,
        )

        if not success:
            return "Arm failed to reach hover position (IK error)", SkillResult.FAILURE

        return f"Hovering above {object_name} at ({x:.2f}, {y:.2f}, {z + hover_height:.2f})", SkillResult.SUCCESS

    def cancel(self):
        self._cancelled = True
        return "Hover cancelled"

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _find_object_with_gemini(self, object_name: str):
        """Ask Gemini to find the object and return (cx, cy) pixel coords."""
        try:
            response = self._gemini.generate_content([
                f"Find the {object_name} in this image. "
                "Return ONLY a valid JSON object with the center pixel: "
                '{"cx": <int>, "cy": <int>}. '
                "If you cannot find it, return: {\"cx\": null, \"cy\": null}.",
                {"inline_data": {"mime_type": "image/jpeg", "data": self.image}},
            ])
            result = json.loads(response.text.strip().strip("```json").strip("```"))
            if result.get("cx") is None:
                return None
            return int(result["cx"]), int(result["cy"])
        except Exception as e:
            self.logger.error(f"Gemini error: {e}")
            return None

    def _get_depth_at_pixel(self, cx: int, cy: int):
        """Subscribe once to the depth topic and return depth in meters at (cx, cy)."""
        try:
            node = rclpy.create_node("hover_depth_reader")
            ok, msg = wait_for_message(
                Image, node, "/mars/main_camera/depth/image_rect_raw", time_to_wait=3.0
            )
            node.destroy_node()
            if not ok:
                return None

            if msg.encoding in ("16UC1", "mono16"):
                dtype = np.uint16
                scale = 0.001  # mm → meters
            elif msg.encoding == "32FC1":
                dtype = np.float32
                scale = 1.0
            else:
                return None

            arr = np.frombuffer(msg.data, dtype=dtype).reshape((msg.height, msg.width))
            # Clamp pixel to image bounds
            cy_clamped = min(max(cy, 0), msg.height - 1)
            cx_clamped = min(max(cx, 0), msg.width - 1)
            return float(arr[cy_clamped, cx_clamped]) * scale
        except Exception as e:
            self.logger.error(f"Depth read error: {e}")
            return None

    def _get_camera_info(self):
        """Get (fx, fy, cx, cy) from the camera info topic."""
        try:
            node = rclpy.create_node("hover_camera_info_reader")
            ok, msg = wait_for_message(
                CameraInfo, node,
                "/mars/main_camera/left/camera_info",
                time_to_wait=3.0,
            )
            node.destroy_node()
            if not ok:
                return None
            # K = [fx, 0, cx, 0, fy, cy, 0, 0, 1]
            return msg.k[0], msg.k[4], msg.k[2], msg.k[5]
        except Exception as e:
            self.logger.error(f"Camera info error: {e}")
            return None

    def _transform_to_base(self, x_cam, y_cam, z_cam):
        """Transform a point from camera optical frame to base_link using TF."""
        try:
            import tf2_ros
            import tf2_geometry_msgs  # noqa: F401 - registers transform support
            from geometry_msgs.msg import PointStamped

            node = rclpy.create_node("hover_tf_reader")
            tf_buffer = tf2_ros.Buffer()
            tf2_ros.TransformListener(tf_buffer, node)

            # Give TF a moment to populate
            rclpy.spin_once(node, timeout_sec=1.0)

            point = PointStamped()
            point.header.frame_id = CAMERA_FRAME
            point.point.x = x_cam
            point.point.y = y_cam
            point.point.z = z_cam

            transformed = tf_buffer.transform(point, BASE_FRAME, timeout=rclpy.duration.Duration(seconds=2.0))
            node.destroy_node()

            return (
                transformed.point.x,
                transformed.point.y,
                transformed.point.z,
            )
        except Exception as e:
            self.logger.error(f"TF transform error: {e}")
            return None
