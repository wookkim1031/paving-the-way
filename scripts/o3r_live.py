"""Serve the two ifm camera heads locally using the camera SDK on a Windows WSL host."""

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import ipaddress
import json
from pathlib import Path
import re
import signal
import struct
import subprocess
import sys
import threading
import time
from urllib.parse import urlsplit

STREAM_NAMES = ("o3r222-color", "o3r225-color", "o3r222-depth", "o3r225-depth")
HEADER = struct.Struct("!BI")
FRESH_SECONDS = 4


def capture(camera_ip):
    """Run in WSL. Subscribe to existing camera streams and write JPEGs to SSH stdout."""
    import cv2
    import numpy as np
    from ifm3dpy.device import O3R
    from ifm3dpy.framegrabber import FrameGrabber, buffer_id

    camera = O3R(camera_ip)
    ports = camera.get().get("ports", {})
    streams = []
    try:
        for index, name in enumerate(STREAM_NAMES):
            port = f"port{index}"
            if port not in ports:
                continue
            is_depth = name.endswith("depth")
            buffer = buffer_id.RADIAL_DISTANCE_IMAGE if is_depth else buffer_id.JPEG_IMAGE
            grabber = FrameGrabber(camera, pcic_port=camera.port(port).pcic_port)
            grabber.start([buffer])
            streams.append((index, grabber, buffer, is_depth))

        if not streams:
            raise RuntimeError("no camera heads detected")
        last_frame = time.monotonic()
        while time.monotonic() - last_frame < FRESH_SECONDS:
            start = time.monotonic()
            for index, grabber, buffer, is_depth in streams:
                ok, frame = grabber.wait_for_frame().wait_for(500)
                if not ok:
                    continue
                pixels = frame.get_buffer(buffer)
                if is_depth:
                    distance = np.asarray(pixels, dtype=np.float32)
                    valid = np.isfinite(distance) & (distance > 0)
                    shades = np.zeros(distance.shape, dtype=np.uint8)
                    if valid.any():
                        near, far = np.percentile(distance[valid], [2, 98])
                        shades[valid] = np.clip((distance[valid] - near) / max(far - near, 0.001), 0, 1) * 255
                    colors = cv2.applyColorMap(shades, cv2.COLORMAP_TURBO)
                    colors[~valid] = 0
                    encoded, pixels = cv2.imencode(".jpg", colors)
                    if not encoded:
                        continue
                jpeg = pixels.tobytes()
                sys.stdout.buffer.write(HEADER.pack(index, len(jpeg)) + jpeg)
                sys.stdout.buffer.flush()
                last_frame = time.monotonic()
            time.sleep(max(0, 0.35 - (time.monotonic() - start)))
    finally:
        for _, grabber, _, _ in streams:
            grabber.stop()


class CameraFeed:
    def __init__(self, host, remote_python, camera_ip):
        self.command = [
            "ssh", "-T", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
            "-o", "ConnectTimeout=5", "-o", "ServerAliveInterval=5", "-o", "ServerAliveCountMax=2",
            "--", host, "wsl", "-e", remote_python, "-", "--capture", "--camera-ip", camera_ip,
        ]
        self.source = Path(__file__).read_bytes()
        self.frames = {}
        self.sequence = 0
        self.lock = threading.Lock()
        self.closed = threading.Event()
        self.process = None
        self.thread = threading.Thread(target=self.read, daemon=True)

    def read(self):
        while not self.closed.is_set():
            try:
                with subprocess.Popen(self.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as process:
                    self.process = process
                    try:
                        process.stdin.write(self.source)
                        process.stdin.close()
                        self.receive_frames(process.stdout)
                    finally:
                        if process.poll() is None:
                            process.terminate()
            except (OSError, ValueError) as error:
                print(f"Camera connection: {error}", file=sys.stderr, flush=True)
            finally:
                self.process = None
            self.closed.wait(2)

    def receive_frames(self, stream):
        while not self.closed.is_set():
            header = stream.read(HEADER.size)
            if len(header) != HEADER.size:
                return
            index, size = HEADER.unpack(header)
            if index >= len(STREAM_NAMES) or not 1 <= size <= 5_000_000:
                raise ValueError("unexpected frame header")
            jpeg = stream.read(size)
            if len(jpeg) != size:
                return
            if not jpeg.startswith(b"\xff\xd8"):
                raise ValueError("invalid JPEG frame")
            with self.lock:
                self.sequence += 1
                self.frames[STREAM_NAMES[index]] = (self.sequence, time.monotonic(), jpeg)

    def status(self):
        now = time.monotonic()
        with self.lock:
            return {
                name: {"sequence": sequence, "live": now - updated < FRESH_SECONDS}
                for name, (sequence, updated, _) in self.frames.items()
            }

    def frame(self, name):
        with self.lock:
            frame = self.frames.get(name)
        return frame[2] if frame else None

    def close(self):
        self.closed.set()
        process = self.process
        if process is not None and process.poll() is None:
            process.terminate()
        self.thread.join(timeout=3)


def serve(args):
    page = Path(__file__).with_suffix(".html").read_bytes()
    feed = CameraFeed(args.host, args.remote_python, str(args.camera_ip))

    class PreviewHandler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def respond(self, body, content_type):
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def do_GET(self):
            local_hosts = {f"localhost:{args.port}", f"127.0.0.1:{args.port}"}
            if self.headers.get("Host") not in local_hosts:
                self.send_error(403)
                return
            path = urlsplit(self.path).path
            if path == "/":
                self.respond(page, "text/html; charset=utf-8")
            elif path == "/status":
                self.respond(json.dumps(feed.status()).encode(), "application/json")
            elif path.startswith("/frames/"):
                jpeg = feed.frame(path.rsplit("/", 1)[-1])
                if jpeg is None:
                    self.send_error(404)
                else:
                    self.respond(jpeg, "image/jpeg")
            else:
                self.send_error(404)

    with ThreadingHTTPServer(("127.0.0.1", args.port), PreviewHandler) as server:
        feed.thread.start()
        print(f"Local: http://localhost:{args.port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            feed.close()


def interrupt(*_):
    raise KeyboardInterrupt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", help="Windows SSH host or alias")
    parser.add_argument("--remote-python", help="Absolute path to the WSL Python with ifm3dpy and OpenCV")
    parser.add_argument("--camera-ip", type=ipaddress.IPv4Address, default="192.168.0.69")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--capture", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.capture:
        capture(str(args.camera_ip))
    else:
        if not args.host or not args.remote_python or not re.fullmatch(r"/[a-zA-Z0-9_./-]+", args.remote_python):
            parser.error("provide --host and an absolute --remote-python path without spaces")
        if not 1 <= args.port <= 65535:
            parser.error("--port must be between 1 and 65535")
        signal.signal(signal.SIGTERM, interrupt)
        serve(args)


if __name__ == "__main__":
    main()
