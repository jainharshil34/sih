"""
Standalone Edge & Telematics Server for NavResilient Engine.

Allows NavResilient to run 100% standalone on laptops, Raspberry Pi, NVIDIA Jetson,
and telematics edge boxes without any mobile application dependency.

Supports:
1. TCP Socket Server: accepts streaming JSON frames over TCP connection.
2. UDP Datagram Listener: high-frequency (10-200Hz) low-overhead telemetry listener.
3. Stdin/Stdout Line Pipe: UNIX-style sub-process stream for local apps and IPC.
4. File/Replay Mode: Replays arbitrary external IMU/GNSS recordings.
"""

from __future__ import annotations

import argparse
import json
import math
import socket
import sys
import threading
import time
from typing import Optional, TextIO, TYPE_CHECKING

from navresilient.contract import DriftCorrectedState, GNSSFix, IMUFrame
if TYPE_CHECKING:
    from navresilient.mapmatching.graph_loader import OSMGraphLoader


MAX_FRAME_BYTES = 4096


def parse_sensor_json(line: str) -> tuple[Optional[str], Optional[IMUFrame | float], Optional[GNSSFix]]:
    """Validate one complete sensor frame before it reaches the estimator."""
    try:
        msg = json.loads(line)
        if not isinstance(msg, dict):
            return None, None, None
        kind = msg.get("type") or ("IMU" if "ax" in msg or "ax_mps2" in msg else "GNSS")
        if not isinstance(kind, str):
            return None, None, None

        def number(*keys, bounds=(-math.inf, math.inf), default=None):
            value = next((msg[k] for k in keys if k in msg), default)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError("Expected a numeric field")
            if not math.isfinite(value) or not bounds[0] <= value <= bounds[1]:
                raise ValueError("Field outside its supported range")
            return float(value)

        kind = kind.upper()
        t = number("timestamp_s", "timestamp", "t", bounds=(0, 1e12))
        if kind == "IMU":
            mag_keys = ("mx_ut", "my_ut", "mz_ut")
            mag = {key: number(key, bounds=(-2000, 2000)) for key in mag_keys} if any(msg.get(key) is not None for key in mag_keys) else {}
            imu = IMUFrame(
                t,
                number("ax_mps2", "ax", bounds=(-500, 500)),
                number("ay_mps2", "ay", bounds=(-500, 500)),
                number("az_mps2", "az", bounds=(-500, 500)),
                number("gx_rads", "gx", "wx", bounds=(-100, 100)),
                number("gy_rads", "gy", "wy", bounds=(-100, 100)),
                number("gz_rads", "gz", "wz", bounds=(-100, 100)),
                **mag,
            )
            return kind, imu, None
        if kind == "GNSS":
            fix = GNSSFix(
                t, number("latitude", "lat", bounds=(-89.99, 89.99)),
                number("longitude", "lon", bounds=(-180, 180)),
                number("altitude_m", "alt", bounds=(-1000, 15000), default=0.0),
                number("speed_mps", "speed", bounds=(0, 150), default=0.0),
                number("heading_deg", "heading", "course", bounds=(0, 360), default=0.0),
                number("accuracy_m", "accuracy", bounds=(0.1, 100), default=2.5),
            )
            return kind, None, fix
        if kind == "GNSS_LOST":
            return kind, t, None
    except (ValueError, OverflowError, RecursionError):
        pass
    return None, None, None


class StandaloneEdgeEngine:
    """Standalone wrapper around NavResilientEngine for Edge and Telematics hardware."""

    def __init__(
        self,
        fs_imu: float = 10.0,
        ref_lat: float = 12.9716,
        ref_lon: float = 77.5946,
        ref_alt: float = 920.0,
        graph_loader: Optional[OSMGraphLoader] = None,
        gnss_timeout_s: float = 1.2,
        enable_residual: bool = False,
        model_path: Optional[str] = "artifacts/models/tcn_velocity.safetensors",
        residual_model_path: Optional[str] = "artifacts/models/ai_residual_net.safetensors",
        native_backend=None,
    ):
        options = dict(fs_imu=fs_imu, ref_lat=ref_lat, ref_lon=ref_lon, ref_alt=ref_alt,
                                   graph_loader=graph_loader, gnss_timeout_s=gnss_timeout_s,
                                   enable_residual=enable_residual, model_path=model_path, residual_model_path=residual_model_path)
        self.engine_options = dict(options, native_backend=native_backend)
        if native_backend:
            self.engine = native_backend.create()
        else:
            from navresilient.engine import NavResilientEngine

            self.engine = NavResilientEngine(**options)
        self._last_stream_time = -1.0
        self._last_imu_time = -1.0

    def process_line(self, line: str) -> Optional[DriftCorrectedState]:
        """Process a single JSON string line."""
        if len(line.encode('utf-8')) > MAX_FRAME_BYTES:
            return None
        msg_type, imu, gnss = parse_sensor_json(line)
        if msg_type is None:
            return None
        t = imu if msg_type == 'GNSS_LOST' else (gnss or imu).timestamp_s
        if t < self._last_stream_time or (msg_type == 'IMU' and t <= self._last_imu_time):
            return None
        self._last_stream_time = t
        if msg_type == 'GNSS_LOST':
            self.engine.mark_gnss_unavailable(t)
        elif gnss is not None:
            self.engine.push_gnss(gnss)
        elif imu is not None:
            self._last_imu_time = t
            try:
                return self.engine.push_imu(imu)
            except ValueError:
                if self.engine_options["native_backend"] is None:
                    raise
        return None

    def run_stdio_pipe(self, in_stream: TextIO = sys.stdin, out_stream: TextIO = sys.stdout):
        """Standard UNIX Stdin/Stdout JSON-lines pipeline for sub-process IPC."""
        while line := in_stream.readline(MAX_FRAME_BYTES + 1):
            if len(line) > MAX_FRAME_BYTES:
                while line and not line.endswith('\n'):
                    line = in_stream.readline(MAX_FRAME_BYTES + 1)
                continue
            state = self.process_line(line)
            if state is not None:
                out_stream.write(state.to_json() + "\n")
                out_stream.flush()

    def run_tcp_server(self, host: str = "127.0.0.1", port: int = 9090, stop_event: Optional[threading.Event] = None):
        """TCP Socket server for remote/telematics hardware streaming."""
        self._require_loopback(host)
        connections = threading.BoundedSemaphore(8)
        server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind((host, port))
        server.listen(5)
        server.settimeout(0.5)

        print(f"[NavResilient Edge] TCP Server listening on {host}:{port}...")

        try:
            while stop_event is None or not stop_event.is_set():
                try:
                    conn, addr = server.accept()
                except socket.timeout:
                    continue

                if not connections.acquire(blocking=False):
                    conn.close()
                    continue
                client_thread = threading.Thread(
                    target=self._handle_tcp_client,
                    args=(conn, stop_event, connections),
                    daemon=True,
                )
                client_thread.start()
        finally:
            server.close()

    @staticmethod
    def _require_loopback(host):
        if host not in ("127.0.0.1", "localhost"):
            raise ValueError("Telemetry listeners require loopback. Use an authenticated adapter for remote devices.")

    def _handle_tcp_client(self, conn, stop_event, connections):
        try:
            with conn, conn.makefile("rb") as reader:
                conn.settimeout(5)
                client = StandaloneEdgeEngine(**self.engine_options)
                while stop_event is None or not stop_event.is_set():
                    line = reader.readline(MAX_FRAME_BYTES + 1)
                    if not line or len(line) > MAX_FRAME_BYTES:
                        break
                    try:
                        state = client.process_line(line.decode("utf-8"))
                    except UnicodeError:
                        continue
                    if state is not None:
                        conn.sendall((state.to_json() + "\n").encode("utf-8"))
        except OSError:
            pass
        finally:
            connections.release()

    def run_udp_server(self, host: str = "127.0.0.1", port: int = 9091, stop_event: Optional[threading.Event] = None):
        """UDP Datagram listener for high-rate (up to 200Hz) embedded sensors."""
        self._require_loopback(host)
        sessions = {}
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.bind((host, port))
        sock.settimeout(0.5)

        print(f"[NavResilient Edge] UDP Datagram Listener on {host}:{port}...")

        try:
            while stop_event is None or not stop_event.is_set():
                try:
                    # Windows raises WSAEMSGSIZE when recvfrom truncates UDP.
                    data, addr = sock.recvfrom(65535)
                except socket.timeout:
                    continue

                if len(data) > MAX_FRAME_BYTES:
                    continue
                try:
                    line = data.decode("utf-8")
                except UnicodeError:
                    continue
                now = time.monotonic()
                for peer, (_, last_seen) in list(sessions.items()):
                    if now - last_seen > 30:
                        del sessions[peer]
                if addr not in sessions:
                    if len(sessions) >= 8 or parse_sensor_json(line)[0] is None:
                        continue
                    sessions[addr] = (StandaloneEdgeEngine(**self.engine_options), now)
                client, _ = sessions[addr]
                sessions[addr] = (client, now)
                state = client.process_line(line)
                if state is not None:
                    resp = (state.to_json() + "\n").encode("utf-8")
                    sock.sendto(resp, addr)
        finally:
            sock.close()
