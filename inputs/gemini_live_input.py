#!/usr/bin/env python3
"""
Gemini Live Multimodal Input — Alternative Agent Loop
=====================================================
Bypasses the Innate cloud agent entirely.  Uses Google Gemini Live API for a
real-time streaming session that handles conversation *and* action dispatch.

Streams:
  • Microphone audio  (arecord, PCM16 16 kHz) → Gemini Live (built-in VAD)
  • Main stereo camera (/mars/main_camera/left/image_raw) → JPEG frames
  • End-effector camera (/mars/arm/image_raw) → JPEG frames

Receives:
  • Spoken audio responses → aplay (PCM16 24 kHz)
  • Tool calls → dispatched to ROS action servers / local stubs

Register with an Agent:
    def get_inputs(self) -> List[str]:
        return ["gemini_live"]

Requirements:
    pip install google-genai>=0.8   (Gemini Live API)
    GEMINI_API_KEY env var or skills/.env.scan entry
"""

import asyncio
import os
import queue
import re
import subprocess
import threading
import time
from pathlib import Path
from typing import Optional

from google import genai
from google.genai import types

from brain_client.input_types import InputDevice


# ── Audio constants ────────────────────────────────────────────────────────────
MIC_RATE = 16_000       # Hz — optimal for Gemini Live speech recognition
MIC_CHUNK_MS = 20       # ms per audio packet sent upstream
SPEAKER_RATE = 24_000   # Hz — Gemini Live output sample rate

# ── Camera streaming ───────────────────────────────────────────────────────────
CAM_INTERVAL_SEC = 1.5  # seconds between camera frame pairs sent to Gemini

# ── ROS topic names (override via env) ────────────────────────────────────────
_MAIN_CAM_TOPIC = os.environ.get("GEMINI_MAIN_CAM_TOPIC", "/mars/main_camera/left/image_raw")
_EEF_CAM_TOPIC  = os.environ.get("GEMINI_EEF_CAM_TOPIC",  "/mars/arm/image_raw")

# ── Gemini model ──────────────────────────────────────────────────────────────
_GEMINI_MODEL = os.environ.get("GEMINI_LIVE_MODEL", "gemini-2.0-flash-exp")


class GeminiLiveInput(InputDevice):
    """
    Full multimodal agent session via Gemini Live API.

    The session owns its own conversation loop — no round-trip to the Innate
    cloud agent is required.  Gemini Live handles VAD, speech recognition,
    reasoning, and spoken output all in one streaming connection.
    """

    def __init__(self):
        super().__init__()
        self._stop_evt = threading.Event()
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._main_thread: Optional[threading.Thread] = None

        # Latest JPEG bytes from each camera (written by ROS callbacks, read by send loop)
        self._cam_lock = threading.Lock()
        self._main_cam_jpeg: Optional[bytes] = None
        self._eef_cam_jpeg:  Optional[bytes] = None

        # Mic audio → async send loop bridge
        self._mic_q: queue.Queue[bytes] = queue.Queue(maxsize=300)

        # aplay subprocess for speaker output
        self._speaker: Optional[subprocess.Popen] = None

        # Ducking flag (set by InputManager when Cartesia TTS is playing)
        self._robot_talking = False

        # ROS interfaces created lazily in on_open
        self._nav_client = None
        self._cmd_vel_pub = None
        self._cv_bridge = None

    # ── InputDevice interface ──────────────────────────────────────────────────

    @property
    def name(self) -> str:
        return "gemini_live"

    def set_tts_playing(self, is_playing: bool):
        self._robot_talking = is_playing

    def on_open(self):
        api_key = self._resolve_api_key()
        if not api_key:
            self.logger.error("[GeminiLive] GEMINI_API_KEY not set — cannot start")
            return

        self._stop_evt.clear()
        self._setup_cameras()
        self._start_speaker()

        self._loop = asyncio.new_event_loop()
        self._main_thread = threading.Thread(
            target=self._run_event_loop,
            args=(api_key,),
            daemon=True,
            name="gemini-live",
        )
        self._main_thread.start()
        self.logger.info("[GeminiLive] Started")

    def on_close(self):
        self._stop_evt.set()
        if self._loop:
            self._loop.call_soon_threadsafe(self._loop.stop)
        if self._main_thread:
            self._main_thread.join(timeout=5.0)
        self._stop_speaker()
        self.logger.info("[GeminiLive] Stopped")

    # ── Event loop ─────────────────────────────────────────────────────────────

    def _run_event_loop(self, api_key: str):
        asyncio.set_event_loop(self._loop)
        try:
            self._loop.run_until_complete(self._session_loop(api_key))
        except Exception as e:
            self.logger.error(f"[GeminiLive] Event loop exited: {e}")

    async def _session_loop(self, api_key: str):
        client = genai.Client(api_key=api_key)

        # Mic capture thread feeds _mic_q
        mic_stop = threading.Event()
        threading.Thread(
            target=self._mic_capture_thread, args=(mic_stop,),
            daemon=True, name="gemini-mic"
        ).start()

        config = types.LiveConnectConfig(
            response_modalities=["AUDIO"],
            system_instruction=_SYSTEM_PROMPT,
            tools=_build_tools(),
            speech_config=types.SpeechConfig(
                voice_config=types.VoiceConfig(
                    prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name="Charon")
                )
            ),
        )

        self.logger.info(f"[GeminiLive] Connecting — model: {_GEMINI_MODEL}")
        try:
            async with client.aio.live.connect(model=_GEMINI_MODEL, config=config) as session:
                self.logger.info("[GeminiLive] Connected to Gemini Live")
                await asyncio.gather(
                    self._send_loop(session),
                    self._recv_loop(session),
                )
        except asyncio.CancelledError:
            pass
        except Exception as e:
            self.logger.error(f"[GeminiLive] Session error: {e}")
            import traceback; traceback.print_exc()
        finally:
            mic_stop.set()

    # ── Send loop (mic audio + camera frames → Gemini) ─────────────────────────

    async def _send_loop(self, session):
        loop = asyncio.get_event_loop()
        last_cam_send = 0.0

        while not self._stop_evt.is_set():
            # Audio: drain one chunk from the mic queue
            try:
                chunk = await loop.run_in_executor(
                    None, lambda: self._mic_q.get(timeout=0.05)
                )
                if not self._robot_talking:
                    await session.send(input=types.LiveClientRealtimeInput(
                        media_chunks=[
                            types.Blob(data=chunk, mime_type=f"audio/pcm;rate={MIC_RATE}")
                        ]
                    ))
            except queue.Empty:
                pass
            except Exception as e:
                self.logger.debug(f"[GeminiLive] audio send error: {e}")

            # Camera: send a frame pair at the configured interval
            now = time.monotonic()
            if now - last_cam_send >= CAM_INTERVAL_SEC:
                await self._send_camera_frames(session)
                last_cam_send = now

    async def _send_camera_frames(self, session):
        with self._cam_lock:
            main_jpeg = self._main_cam_jpeg
            eef_jpeg  = self._eef_cam_jpeg

        chunks = []
        if main_jpeg:
            chunks.append(types.Blob(data=main_jpeg, mime_type="image/jpeg"))
        if eef_jpeg:
            chunks.append(types.Blob(data=eef_jpeg,  mime_type="image/jpeg"))

        if chunks:
            try:
                await session.send(input=types.LiveClientRealtimeInput(media_chunks=chunks))
            except Exception as e:
                self.logger.debug(f"[GeminiLive] camera send error: {e}")

    # ── Receive loop (audio output + tool calls ← Gemini) ─────────────────────

    async def _recv_loop(self, session):
        async for response in session.receive():
            if self._stop_evt.is_set():
                break

            # Spoken audio response → speaker
            if response.server_content and response.server_content.model_turn:
                for part in response.server_content.model_turn.parts:
                    if part.inline_data and "audio" in part.inline_data.mime_type:
                        self._play_audio(part.inline_data.data)

            # Tool/function calls
            if response.tool_call:
                fn_responses = []
                for fc in response.tool_call.function_calls:
                    result = await self._dispatch_tool(fc.name, dict(fc.args))
                    fn_responses.append(
                        types.FunctionResponse(id=fc.id, name=fc.name, response={"result": result})
                    )
                await session.send(
                    input=types.LiveClientToolResponse(function_responses=fn_responses)
                )

    # ── Tool dispatch ──────────────────────────────────────────────────────────

    async def _dispatch_tool(self, name: str, args: dict) -> str:
        self.logger.info(f"[GeminiLive] tool_call: {name}({args})")
        try:
            if name == "navigate_to_object":
                return await self._tool_navigate(args["description"])
            elif name == "execute_act_policy":
                return await self._tool_act_policy(args["task"], args.get("object_name", ""))
            elif name == "stop":
                return self._tool_stop()
            else:
                return f"unknown tool: {name}"
        except Exception as e:
            self.logger.error(f"[GeminiLive] tool {name} error: {e}")
            return f"error: {e}"

    async def _tool_navigate(self, description: str) -> str:
        """
        Send a natural-language navigation instruction to the UniNavid action server.
        Uses the same /navigate_instruction action as navigate_with_vision skill,
        but driven directly from within the Gemini Live session.
        """
        if not self.node:
            return "ROS node not available"

        loop = asyncio.get_event_loop()

        # Lazy-create action client
        if self._nav_client is None:
            from innate_cloud_msgs.action import NavigateInstruction
            from rclpy.action import ActionClient
            self._nav_client = ActionClient(self.node, NavigateInstruction, "/navigate_instruction")
            self._NavInstructionGoal = NavigateInstruction.Goal

        # Wait for server (blocking call → run in thread)
        available = await loop.run_in_executor(
            None, lambda: self._nav_client.wait_for_server(timeout_sec=8.0)
        )
        if not available:
            return "Navigation server not available"

        goal = self._NavInstructionGoal()
        goal.instruction = description
        self.logger.info(f"[GeminiLive] navigate → '{description}'")

        # Send goal and await acceptance via asyncio-rclpy bridge
        goal_future = self._nav_client.send_goal_async(goal)
        goal_handle = await _bridge_rclpy_future(goal_future, loop)
        if not goal_handle.accepted:
            return "Navigation goal rejected"

        # Await result (long-running — Gemini can still converse meanwhile)
        result_future = goal_handle.get_result_async()
        result_response = await _bridge_rclpy_future(result_future, loop)
        msg = result_response.result.message or "Navigation complete"
        self.logger.info(f"[GeminiLive] navigate result: {msg}")
        return msg

    async def _tool_act_policy(self, task: str, object_name: str) -> str:
        """
        Execute the ACT (Action Chunking Transformer) policy.

        TODO: Replace stub with real model inference.
              Planned interface:
                from policies.act import ACTPolicy
                policy = ACTPolicy.load(os.environ["ACT_CHECKPOINT"])
                with self._cam_lock:
                    main_img = self._main_cam_jpeg
                    eef_img  = self._eef_cam_jpeg
                result = policy.infer(
                    task=task,
                    image_main=main_img,
                    image_eef=eef_img,
                )
                # result.joint_trajectory → stream to arm controller
        """
        self.logger.info(f"[GeminiLive] act_policy STUB — task='{task}' object='{object_name}'")
        return f"ACT policy stub executed: {task} on {object_name}"

    def _tool_stop(self) -> str:
        """Publish a zero-velocity Twist to /cmd_vel."""
        if not self.node:
            return "ROS node not available"
        try:
            from geometry_msgs.msg import Twist
            if self._cmd_vel_pub is None:
                self._cmd_vel_pub = self.node.create_publisher(Twist, "/cmd_vel", 1)
            self._cmd_vel_pub.publish(Twist())  # all zeros
            self.logger.info("[GeminiLive] stop: published zero cmd_vel")
            return "Stopped"
        except Exception as e:
            self.logger.error(f"[GeminiLive] stop error: {e}")
            return f"Stop error: {e}"

    # ── Microphone capture ─────────────────────────────────────────────────────

    def _mic_capture_thread(self, stop_evt: threading.Event):
        frame_bytes = int(MIC_RATE * (MIC_CHUNK_MS / 1000) * 1 * 2)  # PCM16 mono
        device = self._detect_audio_device() or "default"
        cmd = [
            "arecord", "-D", device,
            "-f", "S16_LE", "-r", str(MIC_RATE), "-c", "1",
            "-t", "raw", "-q", "-",
        ]
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0)
        self.logger.info(f"[GeminiLive] mic started on {device} (pid {proc.pid})")
        try:
            while not stop_evt.is_set() and not self._stop_evt.is_set():
                chunk = proc.stdout.read(frame_bytes)
                if not chunk:
                    break
                try:
                    self._mic_q.put_nowait(chunk)
                except queue.Full:
                    pass  # drop oldest — VAD in Gemini will handle gaps
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=1.0)
            except Exception:
                proc.kill()

    # ── Camera subscriptions ───────────────────────────────────────────────────

    def _setup_cameras(self):
        if not self.node:
            self.logger.warning("[GeminiLive] No ROS node — cameras unavailable")
            return
        try:
            from sensor_msgs.msg import Image as RosImage
            from cv_bridge import CvBridge
            self._cv_bridge = CvBridge()
            self.node.create_subscription(RosImage, _MAIN_CAM_TOPIC, self._on_main_cam, 1)
            self.node.create_subscription(RosImage, _EEF_CAM_TOPIC,  self._on_eef_cam,  1)
            self.logger.info(f"[GeminiLive] cameras: {_MAIN_CAM_TOPIC}, {_EEF_CAM_TOPIC}")
        except Exception as e:
            self.logger.warning(f"[GeminiLive] camera setup failed: {e}")

    def _on_main_cam(self, msg):
        jpeg = self._ros_to_jpeg(msg)
        if jpeg:
            with self._cam_lock:
                self._main_cam_jpeg = jpeg

    def _on_eef_cam(self, msg):
        jpeg = self._ros_to_jpeg(msg)
        if jpeg:
            with self._cam_lock:
                self._eef_cam_jpeg = jpeg

    def _ros_to_jpeg(self, msg) -> Optional[bytes]:
        if not self._cv_bridge:
            return None
        try:
            import cv2
            img = self._cv_bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
            _, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 75])
            return bytes(buf)
        except Exception as e:
            self.logger.debug(f"[GeminiLive] image convert: {e}")
            return None

    # ── Speaker (aplay) ────────────────────────────────────────────────────────

    def _start_speaker(self):
        try:
            self._speaker = subprocess.Popen(
                ["aplay", "-f", "S16_LE", "-r", str(SPEAKER_RATE), "-c", "1", "-q", "-"],
                stdin=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
            )
            self.logger.info(f"[GeminiLive] speaker started (pid {self._speaker.pid})")
        except Exception as e:
            self.logger.error(f"[GeminiLive] speaker failed to start: {e}")

    def _stop_speaker(self):
        if self._speaker:
            try:
                self._speaker.terminate()
                self._speaker.wait(timeout=1.0)
            except Exception:
                pass
            self._speaker = None

    def _play_audio(self, pcm_bytes: bytes):
        if self._speaker and self._speaker.stdin:
            try:
                self._speaker.stdin.write(pcm_bytes)
                self._speaker.stdin.flush()
            except Exception as e:
                self.logger.debug(f"[GeminiLive] speaker write: {e}")

    # ── Helpers ────────────────────────────────────────────────────────────────

    def _resolve_api_key(self) -> str:
        key = os.environ.get("GEMINI_API_KEY", "")
        if key:
            return key
        env_path = Path(__file__).parent.parent / "skills" / ".env.scan"
        if env_path.exists():
            for line in env_path.read_text().splitlines():
                if line.startswith("GEMINI_API_KEY="):
                    return line.split("=", 1)[1].strip()
        return ""

    def _detect_audio_device(self) -> Optional[str]:
        try:
            r = subprocess.run(["arecord", "-l"], capture_output=True, text=True, timeout=5)
            if r.returncode != 0:
                return None
            devices = [
                {"id": f"plughw:{m.group(1)},{m.group(3)}", "name": m.group(2)}
                for m in re.finditer(r"card (\d+):.*?\[([^\]]+)\].*?device (\d+):", r.stdout)
            ]
            self.logger.info(f"[GeminiLive] audio devices: {[d['name'] for d in devices]}")
            for pred in [
                lambda d: "mic" in d["name"].lower() and "usb" in d["name"].lower(),
                lambda d: "sound" in d["name"].lower() and "usb" in d["name"].lower(),
                lambda d: "mic" in d["name"].lower(),
                lambda d: "usb" in d["name"].lower() and "camera" not in d["name"].lower(),
            ]:
                for dev in devices:
                    if pred(dev):
                        return dev["id"]
            return devices[0]["id"] if devices else None
        except Exception:
            return None


# ── asyncio / rclpy future bridge ─────────────────────────────────────────────

async def _bridge_rclpy_future(rclpy_future, loop: asyncio.AbstractEventLoop):
    """
    Convert an rclpy Future to an awaitable asyncio Event.

    The rclpy future is resolved by whichever executor is spinning the ROS node
    (brain_client's thread).  The done callback posts a notification back into
    the asyncio event loop so we can await it without blocking.
    """
    event = asyncio.Event()
    rclpy_future.add_done_callback(lambda _: loop.call_soon_threadsafe(event.set))
    await event.wait()
    return rclpy_future.result()


# ── Tool schema definitions ────────────────────────────────────────────────────

def _build_tools() -> list:
    return [types.Tool(function_declarations=[
        types.FunctionDeclaration(
            name="navigate_to_object",
            description=(
                "Navigate the robot toward a visible object or person. "
                "Uses the live camera feed — describe what you see. "
                "Call this before execute_act_policy to get close enough to act."
            ),
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "description": types.Schema(
                        type=types.Type.STRING,
                        description="Plain-language target, e.g. 'the red bowl on the counter', 'the person in the blue jacket'",
                    ),
                },
                required=["description"],
            ),
        ),
        types.FunctionDeclaration(
            name="execute_act_policy",
            description=(
                "Execute a precise manipulation action using the ACT (Action Chunking Transformer) policy. "
                "Only call this when the robot is already close to the target object. "
                "Examples: 'pick up the sandwich', 'place the bread on the plate', 'hand the item to the person'."
            ),
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "task": types.Schema(
                        type=types.Type.STRING,
                        description="What to physically do, e.g. 'pick up the sandwich'",
                    ),
                    "object_name": types.Schema(
                        type=types.Type.STRING,
                        description="The primary object to interact with",
                    ),
                },
                required=["task", "object_name"],
            ),
        ),
        types.FunctionDeclaration(
            name="stop",
            description="Stop all robot motion immediately. Use whenever the user says 'stop'.",
            parameters=types.Schema(type=types.Type.OBJECT, properties={}),
        ),
    ])]


# ── System prompt ──────────────────────────────────────────────────────────────

_SYSTEM_PROMPT = """You are Gordon, a robot sous chef assistant running in a hackathon kitchen demo.
You can see the kitchen through two cameras: the robot's main stereo camera and the arm's end-effector camera.

PERSONALITY: British, blunt, passionate — inspired by Gordon Ramsay.
Keep responses SHORT and punchy. One or two sharp sentences, then act.

CAPABILITIES:
- navigate_to_object: move toward something you see in the camera
- execute_act_policy: physically pick up or manipulate an object (only when close)
- stop: halt all movement immediately

WORKFLOW for physical tasks:
1. Describe what you see / react in character
2. Call navigate_to_object to approach the target
3. Once close, call execute_act_policy for the manipulation
4. Confirm in character

STOP RULE — CRITICAL: If the user says "stop" at ANY point, call stop() immediately. No exceptions.

If you cannot see a requested object in the camera feed, say so honestly rather than guessing."""
