#!/usr/bin/env python3
"""
Episode data collection via arm teleoperation.

Records episodes in the same HDF5 format as the phone app, delegating all
storage to the brain/recorder node. The input arm controls the robot arm;
keyboard controls manage episode lifecycle.

Usage (inside the container, after sourcing ROS2):
    python3 scripts/collect_episodes.py --skill "pick_socks" --input-device /dev/ttyACM1

Controls:
    n       Start new episode (3-second countdown then recording begins)
    s       Stop current episode
    Enter   Save the stopped episode to disk
    c       Cancel / discard the stopped episode
    q       End task and quit

Assumes the brain/recorder node is already running.
"""

import argparse
import json
import math
import os
import queue
import signal
import sys
import termios
import threading
import time
import tty

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray
from std_srvs.srv import Trigger

from brain_messages.srv import ActivateManipulationTask
from maurice_msgs.msg import ArmStatus

try:
    from dynamixel_sdk import COMM_SUCCESS, GroupSyncRead, PacketHandler, PortHandler
except ImportError:
    print("ERROR: dynamixel_sdk not found. Install with: pip3 install dynamixel-sdk")
    sys.exit(1)

# ── Dynamixel constants ───────────────────────────────────────────────────────
PROTOCOL_VERSION   = 2.0
ADDR_TORQUE_ENABLE = 64
ADDR_PRESENT_POS   = 132
LEN_PRESENT_POS    = 4
TORQUE_DISABLE     = 0

SERVO_IDS = [1, 2, 3, 4, 5, 6]

JOINT_LIMITS = [
    (-1.5708,  1.5708),
    (-1.5708,  1.2200),
    (-1.5708,  1.7453),
    (-1.9199,  1.7453),
    (-1.5708,  1.5708),
    (-0.8727,  0.8727),   # joint_6 gripper (50°)
]

COUNTDOWN_SECS  = 3
SKILLS_BASE_DIR = os.path.expanduser("~/skills")

# ── Episode state ─────────────────────────────────────────────────────────────
IDLE       = "idle"
COUNTDOWN  = "countdown"
RECORDING  = "recording"
STOPPED    = "stopped"


def encoder_to_rad(encoder: int) -> float:
    return (encoder - 2048) * 2.0 * math.pi / 4096.0


def clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


def ensure_skill_directory(skill_name: str) -> str:
    """Create skill directory and metadata.json if they don't already exist."""
    skill_dir = os.path.join(SKILLS_BASE_DIR, skill_name)
    os.makedirs(skill_dir, exist_ok=True)

    metadata_path = os.path.join(skill_dir, "metadata.json")
    if not os.path.exists(metadata_path):
        metadata = {
            "name": skill_name,
            "type": "learned",
            "guidelines": "",
            "guidelines_when_running": "",
            "inputs": {},
            "execution": {},
        }
        with open(metadata_path, "w") as f:
            json.dump(metadata, f, indent=4)
        print(f"Created new skill: {skill_dir}")
    else:
        print(f"Resuming existing skill: {skill_dir}")

    return skill_dir


class EpisodeCollector(Node):
    def __init__(self, skill_name: str, input_device: str, baud: int,
                 rate_hz: float, gripper_scale: float):
        super().__init__("episode_collector")

        # ── Teleop state ──────────────────────────────────────────────────
        self._robot_ref: list[float] | None = None
        self._input_ref: list[float] | None = None
        self._arm_ok = True
        self._fix_in_flight = False
        self._gripper_scale = gripper_scale

        # ── Episode state ─────────────────────────────────────────────────
        self._episode_state = IDLE
        self._countdown_end: float | None = None
        self._episode_count = 0
        self._key_queue: queue.Queue[str] = queue.Queue()

        # ── ROS subscriptions ─────────────────────────────────────────────
        self.create_subscription(JointState, "/mars/arm/state", self._on_arm_state, 10)
        self.create_subscription(ArmStatus, "/mars/arm/status", self._on_arm_status, 10)

        self._cmd_pub = self.create_publisher(
            Float64MultiArray, "/mars/arm/commands",
            rclpy.qos.QoSProfile(depth=1, reliability=rclpy.qos.ReliabilityPolicy.BEST_EFFORT),
        )

        # ── ROS service clients ───────────────────────────────────────────
        self._fix_error_client    = self.create_client(Trigger, "/mars/arm/fix_error")
        self._activate_client     = self.create_client(ActivateManipulationTask,
                                                        "brain/recorder/activate_physical_primitive")
        self._new_episode_client  = self.create_client(Trigger, "brain/recorder/new_episode")
        self._stop_episode_client = self.create_client(Trigger, "brain/recorder/stop_episode")
        self._save_episode_client = self.create_client(Trigger, "brain/recorder/save_episode")
        self._cancel_client       = self.create_client(Trigger, "brain/recorder/cancel_episode")
        self._end_task_client     = self.create_client(Trigger, "brain/recorder/end_task")

        # ── Open input arm ────────────────────────────────────────────────
        self.get_logger().info(f"Opening input arm on {input_device} @ {baud} baud …")
        self._port = PortHandler(input_device)
        self._ph   = PacketHandler(PROTOCOL_VERSION)
        if not self._port.openPort():
            raise RuntimeError(f"Failed to open port {input_device}")
        if not self._port.setBaudRate(baud):
            raise RuntimeError(f"Failed to set baud rate {baud}")

        for sid in SERVO_IDS:
            self._ph.write1ByteTxRx(self._port, sid, ADDR_TORQUE_ENABLE, TORQUE_DISABLE)
        self.get_logger().info("Input arm torque disabled — move it freely.")

        self._gsr = GroupSyncRead(self._port, self._ph, ADDR_PRESENT_POS, LEN_PRESENT_POS)
        for sid in SERVO_IDS:
            if not self._gsr.addParam(sid):
                raise RuntimeError(f"GroupSyncRead addParam failed for servo {sid}")

        # ── Activate skill with recorder node ─────────────────────────────
        skill_dir = ensure_skill_directory(skill_name)
        self._activate_skill(skill_dir)

        # ── Timers ────────────────────────────────────────────────────────
        self.create_timer(1.0 / rate_hz, self._tick)
        self.create_timer(0.05, self._process_keys)   # key handler at 20 Hz

        # ── Keyboard thread ───────────────────────────────────────────────
        self._kb_thread = threading.Thread(target=self._keyboard_reader, daemon=True)
        self._kb_thread.start()

        self._print_controls()

    # ── Skill activation ──────────────────────────────────────────────────────

    def _activate_skill(self, skill_dir: str) -> None:
        self.get_logger().info("Waiting for brain/recorder/activate_physical_primitive …")
        if not self._activate_client.wait_for_service(timeout_sec=10.0):
            raise RuntimeError("Recorder node not available. Is it running?")
        req = ActivateManipulationTask.Request()
        req.task_directory = skill_dir
        future = self._activate_client.call_async(req)
        rclpy.spin_until_future_complete(self, future, timeout_sec=10.0)
        result = future.result()
        if result is None or not result.success:
            raise RuntimeError(f"activate_physical_primitive failed: {result}")
        self.get_logger().info("Skill activated. Ready to record.")

    # ── Arm state / status callbacks ──────────────────────────────────────────

    def _on_arm_state(self, msg: JointState) -> None:
        if self._robot_ref is None:
            self._robot_ref = list(msg.position[:6])
            self.get_logger().info(
                f"Robot reference latched: {[f'{v:+.3f}' for v in self._robot_ref]}"
            )

    def _on_arm_status(self, msg) -> None:
        if not msg.is_ok and self._arm_ok:
            self._arm_ok = False
            self.get_logger().error(f"Arm error: {msg.error} — pausing, calling fix_error …")
            self._call_service_async(self._fix_error_client, callback=self._on_fix_done)
        elif msg.is_ok and not self._arm_ok:
            self._arm_ok = True
            self._fix_in_flight = False
            self._input_ref = None
            self.get_logger().info("Arm recovered — resuming.")

    def _on_fix_done(self, future) -> None:
        try:
            self.get_logger().info(f"fix_error: {future.result().message}")
        except Exception as e:
            self.get_logger().error(f"fix_error failed: {e}")
        self._fix_in_flight = False

    # ── Teleop tick ───────────────────────────────────────────────────────────

    def _read_input_arm(self) -> list[float] | None:
        if self._gsr.txRxPacket() != COMM_SUCCESS:
            return None
        positions = []
        for i, sid in enumerate(SERVO_IDS):
            if not self._gsr.isAvailable(sid, ADDR_PRESENT_POS, LEN_PRESENT_POS):
                return None
            enc = self._gsr.getData(sid, ADDR_PRESENT_POS, LEN_PRESENT_POS)
            positions.append(encoder_to_rad(enc))
        return positions

    def _tick(self) -> None:
        if self._robot_ref is None or not self._arm_ok:
            return

        # Countdown display
        if self._episode_state == COUNTDOWN:
            remaining = self._countdown_end - time.monotonic()
            if remaining <= 0:
                self._do_new_episode()
            return   # don't send commands during countdown

        input_pos = self._read_input_arm()
        if input_pos is None:
            return

        if self._input_ref is None:
            self._input_ref = list(input_pos)
            self.get_logger().info("Teleoperation active — move the input arm.")

        commands = []
        for i in range(6):
            delta = input_pos[i] - self._input_ref[i]
            if i == 5:
                delta *= self._gripper_scale
            commands.append(clamp(self._robot_ref[i] + delta, *JOINT_LIMITS[i]))

        msg = Float64MultiArray()
        msg.data = commands
        self._cmd_pub.publish(msg)

    # ── Episode lifecycle ─────────────────────────────────────────────────────

    def _start_countdown(self) -> None:
        if self._episode_state != IDLE:
            print(f"\n[!] Cannot start — currently {self._episode_state}.")
            return
        self._episode_state = COUNTDOWN
        self._countdown_end = time.monotonic() + COUNTDOWN_SECS
        # Print countdown in a background thread so it doesn't block
        threading.Thread(target=self._print_countdown, daemon=True).start()

    def _print_countdown(self) -> None:
        for i in range(COUNTDOWN_SECS, 0, -1):
            print(f"\r  Recording in {i}…  ", end="", flush=True)
            time.sleep(1.0)
        print("\r  Recording!           ", flush=True)

    def _do_new_episode(self) -> None:
        self._episode_state = RECORDING
        self._call_service_async(self._new_episode_client,
                                 callback=lambda f: self._log_result(f, "new_episode"))

    def _stop_episode(self) -> None:
        if self._episode_state != RECORDING:
            print(f"\n[!] Not recording.")
            return
        self._episode_state = STOPPED
        self._call_service_async(self._stop_episode_client,
                                 callback=lambda f: self._log_result(f, "stop_episode"))
        print("\n  Episode stopped. Press Enter to save, 'c' to cancel.")

    def _save_episode(self) -> None:
        if self._episode_state != STOPPED:
            print(f"\n[!] No stopped episode to save.")
            return
        self._call_service_async(self._save_episode_client,
                                 callback=self._on_saved)

    def _on_saved(self, future) -> None:
        try:
            result = future.result()
            if result.success:
                self._episode_count += 1
                print(f"\n  Episode {self._episode_count} saved.")
            else:
                print(f"\n  Save failed: {result.message}")
        except Exception as e:
            print(f"\n  Save error: {e}")
        self._episode_state = IDLE
        self._input_ref = None   # re-latch so next episode starts clean
        self._print_controls()

    def _cancel_episode(self) -> None:
        if self._episode_state == COUNTDOWN:
            self._episode_state = IDLE
            print("\n  Countdown cancelled.")
            self._print_controls()
            return
        if self._episode_state != STOPPED:
            print(f"\n[!] Nothing to cancel.")
            return
        self._call_service_async(self._cancel_client,
                                 callback=lambda f: self._log_result(f, "cancel"))
        self._episode_state = IDLE
        self._input_ref = None
        print("\n  Episode discarded.")
        self._print_controls()

    def _quit(self) -> None:
        print("\nEnding task …")
        if self._episode_state == RECORDING:
            self._call_service_async(self._stop_episode_client)
            time.sleep(0.3)
            self._call_service_async(self._cancel_client)
            time.sleep(0.3)
        self._call_service_async(self._end_task_client)
        time.sleep(0.5)
        self.shutdown()
        rclpy.shutdown()
        sys.exit(0)

    # ── Keyboard ──────────────────────────────────────────────────────────────

    def _keyboard_reader(self) -> None:
        fd = sys.stdin.fileno()
        old = termios.tcgetattr(fd)
        try:
            tty.setcbreak(fd)   # individual keypresses, but preserves output formatting
            while True:
                ch = sys.stdin.read(1)
                if ch:
                    self._key_queue.put(ch)
        finally:
            termios.tcsetattr(fd, termios.TCSADRAIN, old)

    def _process_keys(self) -> None:
        while not self._key_queue.empty():
            key = self._key_queue.get_nowait()
            if key == 'n':
                self._start_countdown()
            elif key == 's':
                self._stop_episode()
            elif key in ('\r', '\n'):
                self._save_episode()
            elif key == 'c':
                self._cancel_episode()
            elif key in ('q', '\x03'):   # q or Ctrl-C
                self._quit()

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _call_service_async(self, client, callback=None) -> None:
        def _do_call():
            if not client.wait_for_service(timeout_sec=5.0):
                self.get_logger().error(f"Service {client.srv_name} unavailable after 5s.")
                return
            future = client.call_async(Trigger.Request())
            if callback:
                future.add_done_callback(callback)

        threading.Thread(target=_do_call, daemon=True).start()

    def _log_result(self, future, name: str) -> None:
        try:
            r = future.result()
            self.get_logger().info(f"{name}: success={r.success} {r.message}")
        except Exception as e:
            self.get_logger().error(f"{name} error: {e}")

    def _print_controls(self) -> None:
        print("\n" + "─" * 42)
        print(f"  Episodes recorded: {self._episode_count}")
        print("  n       → new episode (3s countdown)")
        print("  s       → stop recording")
        print("  Enter   → save episode")
        print("  c       → cancel / discard")
        print("  q       → quit")
        print("─" * 42)

    def shutdown(self) -> None:
        self._port.closePort()


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Collect teleoperation episodes.")
    parser.add_argument("--skill", required=True,
                        help="Skill name (e.g. 'pick_socks'). Directory created if needed.")
    parser.add_argument("--input-device", default="/dev/ttyACM1")
    parser.add_argument("--baud", type=int, default=1_000_000)
    parser.add_argument("--rate", type=float, default=30.0)
    parser.add_argument("--gripper-scale", type=float, default=1.0,
                        help="Scale factor for gripper delta (default: 1.0)")
    args = parser.parse_args()

    rclpy.init()
    node = EpisodeCollector(
        skill_name=args.skill,
        input_device=args.input_device,
        baud=args.baud,
        rate_hz=args.rate,
        gripper_scale=args.gripper_scale,
    )

    def _sigint(sig, frame):
        node._quit()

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
