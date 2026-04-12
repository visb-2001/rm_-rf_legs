#!/usr/bin/env python3
"""
Arm teleoperation: mirrors joint positions from a USB-connected Dynamixel arm
to the robot's arm via /mars/arm/commands.

The input arm's torque is disabled so you can move it freely by hand.
On startup both arms' positions are latched as references. Only the delta
from the input arm's starting position is applied to the robot, so the robot
will not move until you move the input arm.

Usage (inside the container, after sourcing ROS2):
    python3 scripts/arm_teleop.py --input-device /dev/ttyACM1
    python3 scripts/arm_teleop.py --input-device /dev/ttyACM1 --rate 50

Assumes servo IDs 1–6 on the input arm (same hardware as the robot).
Press Ctrl+C to stop — the robot arm holds its last commanded position.
"""

import argparse
import math
import signal
import sys

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray
from std_srvs.srv import Trigger

try:
    from dynamixel_sdk import (
        COMM_SUCCESS,
        GroupSyncRead,
        PacketHandler,
        PortHandler,
    )
except ImportError:
    print("ERROR: dynamixel_sdk not found. Install with: pip3 install dynamixel-sdk")
    sys.exit(1)

# ── Dynamixel protocol constants ──────────────────────────────────────────────
PROTOCOL_VERSION   = 2.0
ADDR_TORQUE_ENABLE = 64
ADDR_PRESENT_POS   = 132
LEN_PRESENT_POS    = 4
TORQUE_DISABLE     = 0

# ── Joint configuration (mirrors arm_config.yaml) ─────────────────────────────
SERVO_IDS = [1, 2, 3, 4, 5, 6]

# The robot arm node applies direction flips internally (joints 2,3,4,6) when
# executing commands from /mars/arm/commands. The input arm's raw encoder→rad
# values already land in the correct convention, so no additional flips needed here.
FLIP_INDICES: set[int] = set()

# Position limits in radians from arm_config.yaml (ROS convention, after flip).
JOINT_LIMITS = [
    (-1.5708,  1.5708),   # joint_1
    (-1.5708,  1.2200),   # joint_2
    (-1.5708,  1.7453),   # joint_3
    (-1.9199,  1.7453),   # joint_4
    (-1.5708,  1.5708),   # joint_5
    (-0.8727,  0.8727),   # joint_6  (50°)
]


def encoder_to_rad(encoder: int, joint_idx: int) -> float:
    """Dynamixel encoder (0–4095) → radians in ROS convention (with direction flip)."""
    raw = (encoder - 2048) * 2.0 * math.pi / 4096.0
    return -raw if joint_idx in FLIP_INDICES else raw


def clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


class ArmTeleop(Node):
    def __init__(self, input_device: str, baud: int, rate_hz: float, gripper_scale: float):
        super().__init__("arm_teleop")

        self._robot_ref: list[float] | None = None   # robot position at start
        self._input_ref: list[float] | None = None   # input arm position at start
        self._arm_ok: bool = True
        self._fix_in_flight: bool = False
        self._gripper_scale = gripper_scale

        # ── Subscribe to robot arm state & status ─────────────────────────
        self._state_sub = self.create_subscription(
            JointState, "/mars/arm/state", self._on_arm_state, 10)

        from maurice_msgs.msg import ArmStatus
        self._status_sub = self.create_subscription(
            ArmStatus, "/mars/arm/status", self._on_arm_status, 10)

        self._fix_error_client = self.create_client(Trigger, "/mars/arm/fix_error")

        self._pub = self.create_publisher(
            Float64MultiArray, "/mars/arm/commands",
            rclpy.qos.QoSProfile(depth=1, reliability=rclpy.qos.ReliabilityPolicy.BEST_EFFORT)
        )

        # ── Open input arm ────────────────────────────────────────────────
        self.get_logger().info(f"Opening input arm on {input_device} @ {baud} baud …")
        self._port = PortHandler(input_device)
        self._ph   = PacketHandler(PROTOCOL_VERSION)

        if not self._port.openPort():
            raise RuntimeError(f"Failed to open port {input_device}")
        if not self._port.setBaudRate(baud):
            raise RuntimeError(f"Failed to set baud rate {baud}")

        # Disable torque on input arm so it moves freely
        for sid in SERVO_IDS:
            result, error = self._ph.write1ByteTxRx(
                self._port, sid, ADDR_TORQUE_ENABLE, TORQUE_DISABLE)
            if result != COMM_SUCCESS:
                self.get_logger().warn(
                    f"Could not disable torque on servo {sid}: "
                    f"{self._ph.getTxRxResult(result)} / {self._ph.getRxPacketError(error)}"
                )
        self.get_logger().info("Input arm torque disabled — move it freely.")

        # ── GroupSyncRead for Present Position ────────────────────────────
        self._gsr = GroupSyncRead(self._port, self._ph, ADDR_PRESENT_POS, LEN_PRESENT_POS)
        for sid in SERVO_IDS:
            if not self._gsr.addParam(sid):
                raise RuntimeError(f"GroupSyncRead addParam failed for servo {sid}")

        self._rate_hz = rate_hz
        self._timer = self.create_timer(1.0 / rate_hz, self._tick)
        self.get_logger().info("Waiting for robot arm state …")

    def _on_arm_state(self, msg: JointState):
        if self._robot_ref is None:
            # Latch robot position only once, at startup
            self._robot_ref = list(msg.position[:6])
            self.get_logger().info(
                f"Robot reference latched: {[f'{v:+.3f}' for v in self._robot_ref]}"
            )

    def _on_arm_status(self, msg) -> None:
        if not msg.is_ok and self._arm_ok:
            self._arm_ok = False
            self.get_logger().error(f"Arm error: {msg.error} — pausing commands, calling fix_error …")
            self._call_fix_error()
        elif msg.is_ok and not self._arm_ok:
            self._arm_ok = True
            self._fix_in_flight = False
            # Re-latch input reference so delta resets cleanly after recovery
            self._input_ref = None
            self.get_logger().info("Arm recovered — resuming teleoperation.")

    def _call_fix_error(self) -> None:
        if self._fix_in_flight:
            return
        if not self._fix_error_client.service_is_ready():
            self.get_logger().warn("fix_error service not ready yet.")
            return
        self._fix_in_flight = True
        future = self._fix_error_client.call_async(Trigger.Request())
        future.add_done_callback(self._on_fix_error_done)

    def _on_fix_error_done(self, future) -> None:
        try:
            result = future.result()
            self.get_logger().info(f"fix_error response: {result.message}")
        except Exception as e:
            self.get_logger().error(f"fix_error call failed: {e}")
            self._fix_in_flight = False

    def _read_input_arm(self) -> list[float] | None:
        result = self._gsr.txRxPacket()
        if result != COMM_SUCCESS:
            self.get_logger().warn(
                f"Sync read failed: {self._ph.getTxRxResult(result)}",
                throttle_duration_sec=1.0
            )
            return None

        positions = []
        for i, sid in enumerate(SERVO_IDS):
            if not self._gsr.isAvailable(sid, ADDR_PRESENT_POS, LEN_PRESENT_POS):
                self.get_logger().warn(f"No data for servo {sid}", throttle_duration_sec=1.0)
                return None
            enc = self._gsr.getData(sid, ADDR_PRESENT_POS, LEN_PRESENT_POS)
            positions.append(encoder_to_rad(enc, i))
        return positions

    def _tick(self):
        if self._robot_ref is None:
            return  # still waiting for first robot state

        if not self._arm_ok:
            return  # servo error — fix_error in progress, don't send commands

        input_pos = self._read_input_arm()
        if input_pos is None:
            return

        # Latch input arm reference on first successful read
        if self._input_ref is None:
            self._input_ref = list(input_pos)
            self.get_logger().info(
                f"Input reference latched: {[f'{v:+.3f}' for v in self._input_ref]}"
            )
            self.get_logger().info("Teleoperation active — move the input arm.")

        # command = robot_start + delta_from_input_start
        # Joint 6 (gripper, index 5): scale the delta to account for different gripper hardware.
        commands = []
        for i in range(6):
            delta = input_pos[i] - self._input_ref[i]
            if i == 5:
                delta *= self._gripper_scale
            cmd = self._robot_ref[i] + delta
            lo, hi = JOINT_LIMITS[i]
            commands.append(clamp(cmd, lo, hi))

        msg = Float64MultiArray()
        msg.data = commands
        self._pub.publish(msg)

    def shutdown(self):
        self.get_logger().info("Shutting down — closing input arm port.")
        self._port.closePort()


def main():
    parser = argparse.ArgumentParser(description="Mirror a USB Dynamixel arm to the robot arm.")
    parser.add_argument("--input-device", default="/dev/ttyACM1",
                        help="Serial device for the input arm (default: /dev/ttyACM1)")
    parser.add_argument("--baud", type=int, default=1_000_000,
                        help="Baud rate for the input arm (default: 1000000)")
    parser.add_argument("--rate", type=float, default=30.0,
                        help="Publishing rate in Hz (default: 30)")
    parser.add_argument("--gripper-scale", type=float, default=1.0,
                        help="Scale factor applied to gripper (joint 6) delta only (default: 1.0)")
    args = parser.parse_args()

    rclpy.init()
    node = ArmTeleop(args.input_device, args.baud, args.rate, args.gripper_scale)

    def _sigint(sig, frame):
        node.get_logger().info("Interrupted.")
        node.shutdown()
        node.destroy_node()
        rclpy.shutdown()
        sys.exit(0)

    signal.signal(signal.SIGINT, _sigint)

    try:
        rclpy.spin(node)
    except Exception as e:
        node.get_logger().error(f"Fatal: {e}")
    finally:
        node.shutdown()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
