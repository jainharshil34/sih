"""Score the shared native estimator against paired IO-VNBD on a scheduled outage."""

import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np

from navresilient.evaluate import graph_origin_xy, score
from navresilient.io_vnbd_loader import latlon_to_enu, load_smartphone_drive, load_vehicle_gnss_reference
from navresilient.native_backend import NativeBackend
from navresilient.simulate_gnss_outage import GNSSOutageSimulator
from scripts.diagnose_outage import drift_breakdown


def benchmark(directory, phone, vehicle, start, duration, roads=None):
    drive = load_smartphone_drive(phone)
    (lat, lon), (fix_lat, fix_lon, speed, course) = load_vehicle_gnss_reference(vehicle, drive.t_s)
    east, north = latlon_to_enu(lat, lon)
    drive = replace(drive, lat=lat, lon=lon, x_east_m=east, y_north_m=north, gps_speed_mps=speed,
                    gps_course_rad=course, gnss_lat=fix_lat, gnss_lon=fix_lon, gnss_fresh=None)
    if not 0 < start < start + duration < drive.t_s[-1]:
        raise ValueError("The outage must fit inside the recording")
    simulator = GNSSOutageSimulator(drive, start, duration)
    backend = NativeBackend(NativeBackend.default_library(directory), directory / "velocity.bin", roads)
    estimator = backend.create()
    rows = []
    recovered = False
    try:
        for i, (imu, fix, hidden) in enumerate(simulator.stream_sensors()):
            if hidden and not rows:
                estimator.mark_gnss_unavailable(imu.timestamp_s)
            if fix is not None:
                accepted = estimator.push_gnss(fix)
                recovered |= bool(rows) and accepted
            state = estimator.push_imu(imu)
            if hidden:
                if state.status.value == "INITIALIZING":
                    raise ValueError("No native navigation state during the outage")
                x, y = graph_origin_xy(state.latitude, state.longitude, drive)
                rows.append((i,x,y,state.speed_mps,state.heading_deg,state.map_matched_lat is not None))
    finally:
        estimator.close()
    result = np.asarray(rows)
    ids = result[:, 0].astype(int)
    reference = np.column_stack([east[ids], north[ids]])
    estimate = result[:, 1:3]
    error = score(*estimate.T, *reference.T)
    error.pop("err")
    error.update(drift_breakdown(estimate, reference, speed[ids], course[ids]))
    return {"drive": drive.name, "outage_start_s": start, "outage_duration_s": duration,
            "reference": "paired vehicle GNSS", "offline_map": roads is not None,
            "accepted_reacquisition": recovered, "map_match_frames": int(result[:, 5].sum()), **error}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-dir", type=Path, default=Path("build/native"))
    parser.add_argument("--phone", type=Path, default=Path("data/IO-VNBD/S-Vw12.csv"))
    parser.add_argument("--vehicle", type=Path, default=Path("data/IO-VNBD/V-Vw12.csv"))
    parser.add_argument("--start", type=float, default=20)
    parser.add_argument("--duration", type=float, default=40)
    parser.add_argument("--map", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    report = benchmark(args.native_dir, args.phone, args.vehicle, args.start, args.duration, args.map)
    result = json.dumps(report, indent=2, allow_nan=False)
    if args.out:
        args.out.write_text(result + "\n", encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()
