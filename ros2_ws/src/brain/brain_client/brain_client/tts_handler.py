#!/usr/bin/env python3
"""
Text-to-Speech handler using ElevenLabs API.
Generates speech audio and plays it through the robot's audio system.
"""

import queue
import threading
import time
import subprocess
from typing import Optional

from elevenlabs.client import ElevenLabs
from brain_client.logging_config import UniversalLogger


class TTSHandler:
    """
    Handles text-to-speech conversion using ElevenLabs API and audio playback via aplay.

    Streams raw PCM audio (pcm_44100) directly to aplay, keeping latency low.
    """

    DEFAULT_API_KEY = "sk_80e598322e787eba67006c11cf0a355d31bb0d81465b195f"
    DEFAULT_VOICE_ID = "HuOu88SdaibAYqNxS41p"
    DEFAULT_AGENT_ID = "agent_6601knza92hkegxa1et4e0h7fqem"
    DEFAULT_MODEL_ID = "eleven_turbo_v2_5"

    def __init__(
        self,
        logger,
        api_key: str = DEFAULT_API_KEY,
        voice_id: str = DEFAULT_VOICE_ID,
        agent_id: str = DEFAULT_AGENT_ID,
        tts_status_pub=None,
    ):
        """
        Initialize the TTS handler.

        Args:
            logger: ROS logger instance or any logger
            api_key: ElevenLabs API key
            voice_id: ElevenLabs voice ID to use
            agent_id: ElevenLabs agent ID
            tts_status_pub: Optional ROS publisher for /tts/is_playing status
        """
        self.logger = UniversalLogger(enabled=True, wrapped_logger=logger)
        self.voice_id = voice_id
        self.agent_id = agent_id
        self._api_key = api_key
        self._client: Optional[ElevenLabs] = None
        self.is_playing: bool = False
        self.play_lock = threading.Lock()
        self.tts_status_pub = tts_status_pub

        self._init_client()

    def _init_client(self):
        """Initialize the ElevenLabs client."""
        try:
            self._client = ElevenLabs(api_key=self._api_key)
            self.logger.info(f"✅ ElevenLabs TTS initialized (voice: {self.voice_id})")
        except Exception as e:
            self.logger.error(f"❌ Failed to initialize ElevenLabs client: {e}")
            self._client = None

    def is_available(self) -> bool:
        """Check if TTS is available and configured."""
        return self._client is not None and bool(self._api_key)

    def _publish_tts_status(self, status: str):
        """Publish TTS playback status to /tts/is_playing topic."""
        if self.tts_status_pub:
            try:
                from std_msgs.msg import String
                msg = String()
                msg.data = status
                self.tts_status_pub.publish(msg)
            except Exception as e:
                self.logger.debug(f"Failed to publish TTS status: {e}")

    def speak_text(self, text: str) -> bool:
        """
        Convert text to speech and play it.

        Args:
            text: Text to speak

        Returns:
            True if speech was successfully generated and played, False otherwise
        """
        if not self.is_available():
            self.logger.debug("🔇 TTS not available, skipping speech")
            return False

        if not text or not text.strip():
            self.logger.debug("🔇 Empty text provided, skipping speech")
            return False

        with self.play_lock:
            if self.is_playing:
                self.logger.debug("🔊 Audio already playing, skipping new speech request")
                return False
            self.is_playing = True

        self._publish_tts_status("true")
        t_start = time.perf_counter()
        text_len = len(text)

        try:
            self.logger.info(f"🗣️ TTS start ({text_len} chars): '{text[:60]}{'...' if text_len > 60 else ''}'")

            # mp3_44100_128 works on all ElevenLabs tiers; mpg123 plays MP3 from stdin.
            player = subprocess.Popen(
                ["mpg123", "-q", "-"],
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )

            q: queue.Queue[bytes | None] = queue.Queue()

            def _writer() -> None:
                assert player.stdin is not None
                while True:
                    chunk = q.get()
                    if chunk is None:
                        break
                    try:
                        player.stdin.write(chunk)
                    except BrokenPipeError:
                        break
                try:
                    player.stdin.close()
                except Exception:
                    pass

            writer = threading.Thread(target=_writer, daemon=True)
            writer.start()

            try:
                total_bytes = 0
                chunk_count = 0
                t_first_chunk = None

                t_api = time.perf_counter()
                audio_stream = self._client.text_to_speech.stream(
                    voice_id=self.voice_id,
                    text=text,
                    model_id=self.DEFAULT_MODEL_ID,
                    output_format="mp3_44100_128",
                )

                for chunk in audio_stream:
                    if not chunk:
                        continue
                    chunk_count += 1
                    total_bytes += len(chunk)
                    if t_first_chunk is None:
                        t_first_chunk = time.perf_counter()
                        self.logger.info(
                            f"⏱️ TTS first byte in {(t_first_chunk - t_api)*1000:.0f}ms"
                        )
                    q.put(chunk)

                t_stream_done = time.perf_counter()

                q.put(None)
                writer.join()
                player.wait()
                t_play_done = time.perf_counter()

                if player.returncode == 0:
                    ttfb_ms = (t_first_chunk - t_api) * 1000 if t_first_chunk else 0
                    self.logger.info(
                        f"✅ TTS done ({text_len} chars): "
                        f"TTFB={ttfb_ms:.0f}ms "
                        f"stream={(t_stream_done - t_api)*1000:.0f}ms "
                        f"total={(t_play_done - t_start)*1000:.0f}ms "
                        f"({total_bytes/1024:.0f}KB, {chunk_count} chunks)"
                    )
                    success = True
                else:
                    stderr = player.stderr.read().decode(errors="replace").strip() if player.stderr else ""
                    self.logger.error(f"❌ aplay failed (rc={player.returncode}): {stderr}")
                    success = False

            except Exception as e:
                self.logger.error(f"❌ Streaming TTS failed: {e}")
                q.put(None)
                writer.join(timeout=2)
                try:
                    player.kill()
                except Exception:
                    pass
                success = False

        except Exception as e:
            self.logger.error(f"❌ TTS generation failed: {e}")
            success = False
        finally:
            with self.play_lock:
                self.is_playing = False
            self._publish_tts_status("false")

        return success

    def speak_text_async(self, text: str) -> None:
        """
        Convert text to speech and play it asynchronously in a separate thread.
        Retries once with 1 second gap on failure.

        Args:
            text: Text to speak
        """
        if not self.is_available():
            self.logger.debug("🔇 TTS not available, skipping async speech")
            return

        def speak_thread():
            if not self.speak_text(text):
                self.logger.info("🔄 Retrying TTS after 1 second...")
                time.sleep(1)
                self.speak_text(text)

        threading.Thread(target=speak_thread, daemon=True).start()

    def set_voice(self, voice_id: str) -> bool:
        """
        Set the voice ID for speech synthesis.

        Args:
            voice_id: New ElevenLabs voice ID to use

        Returns:
            True if voice was set successfully
        """
        self.voice_id = voice_id
        self.logger.info(f"✅ Voice updated to: {voice_id}")
        return True

    def close(self):
        """Clean up resources."""
        self._client = None
        self.logger.info("🔇 TTS handler closed")
