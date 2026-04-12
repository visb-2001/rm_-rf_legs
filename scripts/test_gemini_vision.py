#!/usr/bin/env python3
"""
Test Gemini vision - identify an object in the camera and return pixel coordinates.

Usage:
  python3 test_gemini_vision.py --stream
  Then type what to find in the terminal and press Enter.
"""

import os
import sys
import base64
import argparse
import json
import time
import threading

import cv2
import numpy as np

from google import genai
from google.genai import types

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import CompressedImage

CAMERA_TOPIC = "/mars/main_camera/left/image_raw/compressed"
MODEL = "gemini-2.5-flash-lite"

# Shared state between threads
current_frame = [None]
latest_annotated = [b""]
last_result = [None]  # {"cx", "cy", "w", "h", "label"}


def annotate(frame_bytes, coords, label):
    arr = np.frombuffer(frame_bytes, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    cx, cy = coords.get("cx"), coords.get("cy")
    if cx is not None:
        w = max(coords.get("w") or 100, 100)
        h = max(coords.get("h") or 100, 100)
        x1, y1 = cx - w // 2, cy - h // 2
        x2, y2 = cx + w // 2, cy + h // 2
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 6)
        cv2.rectangle(img, (x1-2, y1-2), (x2+2, y2+2), (255, 255, 255), 2)
        cv2.putText(img, label.upper(), (x1, max(y1 - 15, 30)), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (255, 255, 255), 6)
        cv2.putText(img, label.upper(), (x1, max(y1 - 15, 30)), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (0, 0, 255), 3)
    else:
        cv2.putText(img, f"{label.upper()} NOT FOUND", (30, 80), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (255, 255, 255), 6)
        cv2.putText(img, f"{label.upper()} NOT FOUND", (30, 80), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (0, 0, 255), 3)
    _, buf = cv2.imencode(".jpg", img)
    return buf.tobytes()


def ros_thread():
    """Continuously grab camera frames."""
    rclpy.init()
    node = Node("gemini_vision")
    def cb(msg): current_frame[0] = bytes(msg.data)
    node.create_subscription(CompressedImage, CAMERA_TOPIC, cb, 1)
    print("Camera connected.")
    rclpy.spin(node)


def stream_thread():
    """Serve the annotated stream on port 8081."""
    from http.server import HTTPServer, BaseHTTPRequestHandler

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/stream":
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()
                try:
                    while True:
                        frame = latest_annotated[0] or current_frame[0]
                        if frame:
                            self.wfile.write(b"--frame\r\n")
                            self.wfile.write(b"Content-Type: image/jpeg\r\n\r\n")
                            self.wfile.write(frame)
                            self.wfile.write(b"\r\n")
                        threading.Event().wait(0.05)
                except Exception:
                    pass
            else:
                html = b"<html><body style='margin:0;background:#000;'><img src='/stream' style='width:100%;height:100vh;object-fit:contain;'></body></html>"
                self.send_response(200)
                self.send_header("Content-Type", "text/html")
                self.end_headers()
                self.wfile.write(html)
        def log_message(self, *a): pass

    HTTPServer(("0.0.0.0", 8081), Handler).serve_forever()


def ask_gemini(prompt_text):
    """Run one Gemini detection on the current frame."""
    frame = current_frame[0]
    if frame is None:
        print("No camera frame yet.")
        return

    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    b64 = base64.b64encode(frame).decode()

    full_prompt = (
        prompt_text +
        ' Return ONLY valid JSON: {"cx": <int>, "cy": <int>, "w": <int>, "h": <int>}. '
        'If not found: {"cx": null, "cy": null, "w": null, "h": null}.'
    )

    print("Asking Gemini...")
    response = client.models.generate_content(
        model=MODEL,
        contents=[
            types.Part.from_bytes(data=base64.b64decode(b64), mime_type="image/jpeg"),
            full_prompt,
        ],
    )
    print(f"Gemini: {response.text}")

    try:
        coords = json.loads(response.text.strip().strip("```json").strip("```").strip())
        latest_annotated[0] = annotate(frame, coords, prompt_text.split()[0])
        last_result[0] = coords
        if coords.get("cx") is not None:
            print(f"Found at ({coords['cx']}, {coords['cy']})")
        else:
            print("Not found in image.")
    except Exception as e:
        print(f"Parse error: {e}")


if __name__ == "__main__":
    threading.Thread(target=ros_thread, daemon=True).start()
    threading.Thread(target=stream_thread, daemon=True).start()

    # Wait for camera
    print("Waiting for camera...")
    while current_frame[0] is None:
        time.sleep(0.1)

    print("\nOpen http://172.17.30.34:8081 in your browser")
    print("Type what to find and press Enter (e.g. 'soda can on the table')")
    print("Type 'quit' to exit\n")

    while True:
        try:
            user_input = input("> ").strip()
            if not user_input:
                continue
            if user_input.lower() == "quit":
                break
            ask_gemini(user_input)
        except (KeyboardInterrupt, EOFError):
            break
