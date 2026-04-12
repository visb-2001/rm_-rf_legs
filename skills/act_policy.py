#!/usr/bin/env python3
"""
ACT Policy Skill — Action Chunking Transformer
===============================================
Entry point for the low-level VLA manipulation policy.

Called either by the cloud Gordon agent (as a skill tool call) or directly
by GeminiLiveInput via its execute_act_policy tool.

Current state: STUB.  Logs the intended action and returns success so the
rest of the pipeline can be tested end-to-end before the model is ready.

Expected interface once the ACT model is trained and exported
──────────────────────────────────────────────────────────────
    from policies.act import ACTPolicy

    policy = ACTPolicy.load(
        checkpoint=os.environ["ACT_CHECKPOINT_PATH"],   # .pt / .onnx file
        config=os.environ.get("ACT_CONFIG_PATH"),
    )

    result = policy.infer(
        task_description=task,        # natural-language label
        image_main=main_jpeg_bytes,   # stereo left camera, JPEG
        image_eef=eef_jpeg_bytes,     # end-effector camera, JPEG
        proprio=joint_positions,      # optional: current joint angles (list[float])
    )
    # result.joint_trajectory: list of dicts  [{joint_name: angle_rad, ...}, ...]
    # result.gripper_commands:  list of floats [0.0 (open) … 1.0 (closed)]

    for angles, gripper in zip(result.joint_trajectory, result.gripper_commands):
        if self._cancelled:
            return "Cancelled", SkillResult.CANCELLED
        self.manipulation.move_to_joint_positions(angles, duration=0.05)
        self.manipulation.set_gripper(gripper)
"""

import base64
import os

from brain_client.skill_types import RobotState, RobotStateType, Skill, SkillResult


class ActPolicy(Skill):
    """
    Runs the ACT (Action Chunking Transformer) policy for manipulation tasks.

    Takes a task description and the current camera images, runs inference,
    and streams the resulting joint trajectory to the arm controller.
    """

    # Camera images injected by brain_client before execute() is called
    main_image = RobotState(RobotStateType.LAST_MAIN_CAMERA_IMAGE_B64)
    # TODO: register end-effector camera as a RobotStateType so it can be
    #       injected the same way:
    #   eef_image = RobotState(RobotStateType.LAST_EEF_CAMERA_IMAGE_B64)

    def __init__(self, logger):
        super().__init__(logger)
        self._cancelled = False

    @property
    def name(self) -> str:
        return "act_policy"

    def guidelines(self) -> str:
        return (
            "Execute a precise physical manipulation action using the ACT policy. "
            "Use only after the robot is already close to the target object — "
            "navigate first if needed. "
            "Required params: 'task' (what to do) and 'object_name' (what to act on). "
            "Examples: task='pick up the sandwich' object_name='sandwich', "
            "task='hand the item to the person' object_name='bread roll'."
        )

    def execute(self, task: str, object_name: str):
        """
        Args:
            task:        Full description of the action, e.g. "pick up the sandwich"
            object_name: Primary object to interact with, e.g. "sandwich"

        Returns:
            (message: str, SkillResult)
        """
        if not self.main_image:
            return "No camera image available for policy inference", SkillResult.FAILURE

        self._cancelled = False
        self._send_feedback(f"ACT policy: {task}")
        self.logger.info(f"[ActPolicy] task='{task}' object='{object_name}'")

        # ── Step 1: decode camera frames ──────────────────────────────────────
        try:
            main_jpeg = base64.b64decode(self.main_image)
        except Exception as e:
            return f"Failed to decode camera image: {e}", SkillResult.FAILURE

        # eef_jpeg = base64.b64decode(self.eef_image)  # TODO: when available

        # ── Step 2: run ACT policy inference ─────────────────────────────────
        #
        # TODO: replace the lines below with real model inference
        #
        # checkpoint = os.environ.get("ACT_CHECKPOINT_PATH", "")
        # if not checkpoint:
        #     return "ACT_CHECKPOINT_PATH not set", SkillResult.FAILURE
        #
        # from policies.act import ACTPolicy
        # model = ACTPolicy.load(checkpoint)
        # result = model.infer(
        #     task_description=task,
        #     image_main=main_jpeg,
        #     image_eef=eef_jpeg,
        # )
        # action_trajectory = result.joint_trajectory  # [{joint: angle, ...}, ...]
        # gripper_commands   = result.gripper_commands  # [float, ...]

        # ── Step 3: stream joint trajectory to arm controller ─────────────────
        #
        # TODO: uncomment once manipulation interface and policy inference are ready
        #
        # for i, (angles, gripper) in enumerate(zip(action_trajectory, gripper_commands)):
        #     if self._cancelled:
        #         return "Cancelled", SkillResult.CANCELLED
        #     self._send_feedback(f"Step {i+1}/{len(action_trajectory)}")
        #     success = self.manipulation.move_to_joint_positions(angles, duration=0.05)
        #     if not success:
        #         return f"Arm failed at step {i+1}", SkillResult.FAILURE
        #     self.manipulation.set_gripper(gripper)

        # ── STUB: log and return success so the pipeline can be tested ────────
        self.logger.warning(
            f"[ActPolicy] STUB — policy not yet implemented. "
            f"Would execute: task='{task}' object='{object_name}'"
        )
        self._send_feedback(f"(stub) {task}")
        return f"ACT policy stub: '{task}' on '{object_name}'", SkillResult.SUCCESS

    def cancel(self):
        self._cancelled = True
        return "ACT policy cancelled"
