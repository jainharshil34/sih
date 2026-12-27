"""Adapter between the packaged C ABI and the existing edge sensor contract."""

import ctypes as c
import gzip
import math
from pathlib import Path
import sys
import time

from navresilient.contract import DriftCorrectedState, SystemStatus


class _Config(c.Structure):
    _fields_ = [(field, c.c_double) for field in (
        "timeout", "accel_noise", "gyro_noise", "accel_bias_walk", "gyro_bias_walk",
        "forward_x", "forward_y", "forward_z",
    )]


class _State(c.Structure):
    _fields_ = [(field, c.c_double) for field in (
        "time", "lat", "lon", "alt", "speed", "heading", "uncertainty", "map_lat", "map_lon",
    )] + [(field, c.c_int) for field in ("mode", "calibrated", "model", "map", "shock", "stopped")]


_Vec = c.c_double * 3
_Modes = (SystemStatus.INITIALIZING, SystemStatus.GNSS_LOCKED, SystemStatus.GNSS_DENIED_INS, SystemStatus.REACQUIRED)


class NativeBackend:
    """Load immutable assets once, then create one estimator per sensor stream."""

    def __init__(self, library, model, road_map=None, sensor="mems", timeout=1.2):
        self.library = c.CDLL(str(Path(library).resolve()))
        self.config = _Config(timeout, *({"mems": (.55, .035, .018, .001), "fog": (.18, .004, .01, .0001)}[sensor]), 1, 0, 0)
        self.model = self._read(Path(model), 1024 * 1024)
        self.roads = self._read(Path(road_map), 2 * 1024 * 1024) if road_map else None
        ptr = c.c_void_p
        dbl = c.c_double
        signatures = {
            "nr_create": ([c.POINTER(_Config)], ptr),
            "nr_destroy": ([ptr], None),
            "nr_load_model": ([ptr, c.c_char_p, c.c_size_t], c.c_int),
            "nr_load_map": ([ptr, c.c_char_p, c.c_size_t], c.c_int),
            "nr_fix": ([ptr] + [dbl] * 7, c.c_int),
            "nr_signal_lost": ([ptr], None),
            "nr_step": ([ptr, dbl] + [c.POINTER(dbl)] * 4 + [c.POINTER(_State)], c.c_int),
        }
        for name, (args, result) in signatures.items():
            fn = getattr(self.library, name)
            fn.argtypes = args
            fn.restype = result

    @staticmethod
    def default_library(folder):
        name = "navresilient_core.dll" if sys.platform == "win32" else (
            "libnavresilient_core.dylib" if sys.platform == "darwin" else "libnavresilient_core.so"
        )
        return Path(folder) / name

    @staticmethod
    def _read(path, capacity):
        opener = gzip.open if path.suffix == ".gz" else open
        if path.stat().st_size > capacity:
            raise ValueError(f"Asset exceeds {capacity} bytes: {path.name}")
        with opener(path, "rb") as stream:
            data = stream.read(capacity + 1)
        if not 0 < len(data) <= capacity:
            raise ValueError(f"Invalid native asset size: {path.name}")
        return data

    def create(self):
        return NativeEstimator(self)


class NativeEstimator:
    def __init__(self, backend):
        self._library = backend.library
        self._instance = self._library.nr_create(c.byref(backend.config))
        if not self._instance:
            raise ValueError("Invalid native estimator configuration")
        if not self._library.nr_load_model(self._instance, backend.model, len(backend.model)) or (
            backend.roads is not None and not self._library.nr_load_map(self._instance, backend.roads, len(backend.roads))
        ):
            self.close()
            raise ValueError("Invalid NVT1/NVT2 model or NVR1 map")
        self._state = _State()
        self._acc, self._gyro, self._mag = _Vec(), _Vec(), _Vec()

    def close(self):
        if self._instance:
            self._library.nr_destroy(self._instance)
            self._instance = None

    def __del__(self):
        self.close()

    def push_gnss(self, fix):
        return bool(self._library.nr_fix(self._instance, fix.timestamp_s, fix.latitude, fix.longitude,
                                         fix.altitude_m, fix.speed_mps, math.radians(fix.heading_deg), fix.accuracy_m))

    def mark_gnss_unavailable(self, _timestamp):
        self._library.nr_signal_lost(self._instance)

    def push_imu(self, frame):
        start = time.perf_counter()
        self._acc[:] = (frame.ax_mps2, frame.ay_mps2, frame.az_mps2)
        self._gyro[:] = (frame.gx_rads, frame.gy_rads, frame.gz_rads)
        mag = None
        if frame.mx_ut is not None and frame.my_ut is not None and frame.mz_ut is not None:
            self._mag[:] = (frame.mx_ut, frame.my_ut, frame.mz_ut)
            mag = self._mag
        state = self._state
        if not self._library.nr_step(self._instance, frame.timestamp_s, self._acc, self._gyro, None, mag, c.byref(state)):
            raise ValueError("Native estimator rejected IMU frame")
        have_fix = state.mode != 0
        return DriftCorrectedState(
            timestamp_s=state.time, latitude=state.lat if have_fix else 0.0, longitude=state.lon if have_fix else 0.0,
            altitude_m=state.alt if have_fix else 0.0, speed_mps=state.speed, speed_kmh=state.speed * 3.6,
            heading_deg=math.degrees(state.heading) % 360, status=_Modes[state.mode], drift_pct=None,
            pos_uncertainty_1sigma_m=state.uncertainty, is_stationary=bool(state.stopped), pothole_detected=bool(state.shock),
            map_matched_lat=state.map_lat if state.map else None, map_matched_lon=state.map_lon if state.map else None,
            engine_latency_ms=(time.perf_counter() - start) * 1000, velocity_model_active=bool(state.model),
        )
