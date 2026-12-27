"""
Simulate Realistic GNSS Outage Scenarios on IO-VNBD / Inertial Drive Data.

Generates structured multi-rate sensor streams (IMU at 10-100Hz, GNSS at 1Hz)
with configurable blackout windows for SIH26168 benchmark verification.
"""

from __future__ import annotations

import argparse
import math
from typing import Generator, List, Optional, Tuple

import numpy as np

from navresilient.contract import GNSSFix, IMUFrame
from navresilient.io_vnbd_loader import ParsedDrive, load_smartphone_drive


class GNSSOutageSimulator:
    """Streams synchronized IMUFrames and intermittent GNSSFixes with simulated blackouts."""

    def __init__(
        self,
        drive: ParsedDrive,
        outage_start_s: float = 30.0,
        outage_duration_s: float = 60.0,
        gnss_rate_hz: float = 1.0,
        gnss_noise_std_m: float = 0.0,
        seed: int = 0,
    ):
        self.drive = drive
        self.outage_start_s = outage_start_s
        self.outage_end_s = outage_start_s + outage_duration_s
        self.gnss_interval_s = 1.0 / gnss_rate_hz
        self.gnss_noise_std_m = gnss_noise_std_m
        self.seed = seed

    def stream_sensors(self) -> Generator[Tuple[IMUFrame, Optional[GNSSFix], bool], None, None]:
        """Generator yielding (imu_frame, optional_gnss_fix, is_in_outage) at each IMU timestep."""
        n = len(self.drive.t_s)
        last_gnss_t = -1e9
        rng = np.random.default_rng(self.seed)

        for i in range(n):
            t = float(self.drive.t_s[i])
            is_outage = (self.outage_start_s <= t <= self.outage_end_s)

            # IMU Frame (10 Hz)
            has_mag = (self.drive.mag is not None and len(self.drive.mag) > i)
            imu_frame = IMUFrame(
                timestamp_s=t,
                ax_mps2=float(self.drive.acc_raw[i, 0]),
                ay_mps2=float(self.drive.acc_raw[i, 1]),
                az_mps2=float(self.drive.acc_raw[i, 2]),
                gx_rads=float(self.drive.gyro[i, 0]),
                gy_rads=float(self.drive.gyro[i, 1]),
                gz_rads=float(self.drive.gyro[i, 2]),
                mx_ut=float(self.drive.mag[i, 0]) if has_mag else None,
                my_ut=float(self.drive.mag[i, 1]) if has_mag else None,
                mz_ut=float(self.drive.mag[i, 2]) if has_mag else None
            )

            # GNSS Fix (1 Hz when signal available)
            gnss_fix = None
            # Recorded receiver arrivals already define their cadence. A second
            # 1 Hz throttle would discard near-1 Hz fixes on timestamp jitter.
            fresh = (t - last_gnss_t) >= self.gnss_interval_s - 1e-8
            if self.drive.gnss_fresh is not None:
                fresh = self.drive.gnss_fresh[i]
            if fresh and not is_outage:
                # Add small simulated horizontal GPS noise
                noise_lat = rng.normal(0, self.gnss_noise_std_m / 111320.0)
                noise_lon = rng.normal(0, self.gnss_noise_std_m / (111320.0 * math.cos(math.radians(self.drive.lat[i]))))
                
                gnss_fix = GNSSFix(
                    timestamp_s=t,
                    latitude=float((self.drive.gnss_lat if self.drive.gnss_lat is not None else self.drive.lat)[i] + noise_lat),
                    longitude=float((self.drive.gnss_lon if self.drive.gnss_lon is not None else self.drive.lon)[i] + noise_lon),
                    altitude_m=920.0,
                    speed_mps=float(self.drive.gps_speed_mps[i]),
                    heading_deg=float(math.degrees(self.drive.gps_course_rad[i])) % 360.0,
                    accuracy_m=max(2.0, self.gnss_noise_std_m)
                )
                last_gnss_t = t

            yield imu_frame, gnss_fix, is_outage
