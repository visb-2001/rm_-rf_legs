#!/usr/bin/env python3
"""
Diagnostic tool for arm teleoperation mapping.

Scans the input arm for servo IDs, reads their raw encoder values,
and compares against the robot arm's current joint state.

Usage:
    python3 scripts/arm_teleop_debug.py --input-device /dev/ttyACM1
"""

import argparse
import math
import sys
import time

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState

try:
    from dynamixel_sdk import COMM_SUCCESS, PacketHandler, PortHandler
except ImportError:
    print("ERROR: dynamixel_sdk not found.")
    sys.exit(1)

PROTOCOL_VERSION = 2.0
ADDR_TORQUE_ENABLE = 64
ADDR_PRESENT_POS   = 132
TORQUE_DISABLE     = 0

FLIP_INDICES: set[int] = set()  # input arm raw enc→rad already in ROS convention

JOINT_NAMES = ["joint_1", "joint_2", "joint_3", "joint_4", "joint_5", "joint_6"]


def enc_to_rad(enc: int, flip: bool) -> float:
    raw = (enc - 2048) * 2.0 * math.pi / 4096.0
    return -raw if flip else raw


def scan_servos(port, ph, id_range=range(1, 21)) -> list[int]:
    found = []
    for sid in id_range:
        _, result, error = ph.ping(port, sid)
        if result == COMM_SUCCESS:
            found.append(sid)
            print(f"  Found servo ID {sid}")
    return found


def read_position(port, ph, sid: int) -> int | None:
    enc, result, error = ph.read4ByteTxRx(port, sid, ADDR_PRESENT_POS)
    if result != COMM_SUCCESS:
        return None
    return enc


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-device", default="/dev/ttyACM1")
    parser.add_argument("--baud", type=int, default=1_000_000)
    parser.add_argument("--watch", action="store_true",
                        help="Keep printing live values after initial scan")
    args = parser.parse_args()

    # ── Open input arm ────────────────────────────────────────────────────
    port = PortHandler(args.input_device)
    ph   = PacketHandler(PROTOCOL_VERSION)

    if not port.openPort():
        print(f"ERROR: Could not open {args.input_device}")
        sys.exit(1)
    if not port.setBaudRate(args.baud):
        print(f"ERROR: Could not set baud rate {args.baud}")
        sys.exit(1)

    print(f"\nScanning {args.input_device} for servo IDs 1–20 …")
    found_ids = scan_servos(port, ph)
    if not found_ids:
        print("No servos found! Check device path, baud rate, and power.")
        port.closePort()
        sys.exit(1)
    print(f"\nFound {len(found_ids)} servo(s): {found_ids}\n")

    # Disable torque on input arm
    for sid in found_ids:
        ph.write1ByteTxRx(port, sid, ADDR_TORQUE_ENABLE, TORQUE_DISABLE)

    # ── Get robot arm state via ROS2 ──────────────────────────────────────
    rclpy.init()
    node = Node("arm_teleop_debug")
    robot_state: list[float] | None = None

    def on_state(msg: JointState):
        nonlocal robot_state
        robot_state = list(msg.position[:6])

    node.create_subscription(JointState, "/mars/arm/state", on_state, 10)

    print("Waiting for /mars/arm/state … (is the arm node running?)")
    deadline = time.time() + 5.0
    while robot_state is None and time.time() < deadline:
        rclpy.spin_once(node, timeout_sec=0.1)

    if robot_state is None:
        print("WARNING: No robot arm state received — robot columns will show N/A\n")

    # ── Print comparison table ────────────────────────────────────────────
    def print_table():
        print("\n{:<10} {:<12} {:<14} {:<14} {:<14}".format(
            "Servo ID", "Encoder", "Input(rad)", "Robot jN", "Robot(rad)"))
        print("-" * 68)
        for i, sid in enumerate(found_ids):
            enc = read_position(port, ph, sid)
            if enc is None:
                print(f"  {sid:<8} READ FAIL")
                continue
            flip = i in FLIP_INDICES
            input_rad = enc_to_rad(enc, flip)
            if robot_state and i < 6:
                robot_rad = robot_state[i]
                joint_name = JOINT_NAMES[i]
            else:
                robot_rad = None
                joint_name = "N/A"
            robot_str = f"{robot_rad:+.4f}" if robot_rad is not None else "N/A"
            print(f"  {sid:<8} {enc:<12} {input_rad:+.4f}         {joint_name:<14} {robot_str}")
        print()

    print_table()

    if args.watch:
        print("Live mode — move the input arm and watch values change. Ctrl+C to stop.\n")
        try:
            while True:
                rclpy.spin_once(node, timeout_sec=0.0)
                print_table()
                time.sleep(0.3)
        except KeyboardInterrupt:
            pass

    port.closePort()
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
