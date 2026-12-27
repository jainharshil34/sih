"""Measure speed and course errors during an IO-VNBD replay, with independent road data."""

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from navresilient.engine import NavResilientEngine
from navresilient.evaluate import graph_origin_xy, score
from navresilient.io_vnbd_loader import (
    latlon_to_enu, load_smartphone_drive, load_vehicle_gnss_reference,
)
from navresilient.mapmatching.graph_loader import OSMGraphLoader
from navresilient.simulate_gnss_outage import GNSSOutageSimulator


def drift_breakdown(est_xy, ref_xy, speed, course):
    error = est_xy - ref_xy
    stats = {"first_hidden_error_m": float(np.linalg.norm(error[0]))}
    if speed[-1] <= 1 or not np.isfinite(course[-1]):
        return stats
    heading = course[-1]
    east, north = error[-1]
    stats["endpoint_ahead_m"] = float(east * np.sin(heading) + north * np.cos(heading))
    stats["endpoint_right_m"] = float(east * np.cos(heading) - north * np.sin(heading))
    return stats


def diagnose(phone, vehicle, map_path, start, duration):
    drive = load_smartphone_drive(phone)
    (lat, lon), (fix_lat, fix_lon, speed, course) = load_vehicle_gnss_reference(vehicle, drive.t_s)
    east, north = latlon_to_enu(lat, lon)
    drive = replace(drive, lat=lat, lon=lon, x_east_m=east, y_north_m=north,
                    gps_speed_mps=speed, gps_course_rad=course, gnss_lat=fix_lat, gnss_lon=fix_lon, gnss_fresh=None)
    if not (0 < start < start + duration < drive.t_s[-1]):
        raise ValueError("The scheduled outage must fit inside the recording")
    graph = OSMGraphLoader(ref_lat=float(lat[0]), ref_lon=float(lon[0]))
    graph.load_snapshot(map_path)
    sim = GNSSOutageSimulator(drive, start, duration)
    output = {}
    for name, use_ai, graph_loader in (
        ("inertial", False, None), ("inertial_map", False, graph),
        ("ai", True, None), ("ai_map", True, graph),
    ):
        engine = NavResilientEngine(fs_imu=drive.fs, graph_loader=graph_loader,
                                    enable_ai_velocity=use_ai, enable_residual=False)
        outage = []
        for i, (imu, fix, hidden) in enumerate(sim.stream_sensors()):
            if fix is not None:
                engine.push_gnss(fix)
            state = engine.push_imu(imu)
            if not hidden:
                continue
            x, y = graph_origin_xy(state.latitude, state.longitude, drive)
            outage.append((i, x, y, state.speed_mps, np.radians(state.heading_deg),
                           state.map_matched_lat is not None))
        results = np.array(outage)
        indices = results[:, 0].astype(int)
        err_speed = results[:, 3] - speed[indices]
        err_course = np.degrees(np.angle(np.exp(1j * (results[:, 4] - course[indices]))))
        metrics = score(results[:, 1], results[:, 2], east[indices], north[indices])
        metrics.pop("err")
        metrics.update(drift_breakdown(results[:, 1:3], np.column_stack([east[indices], north[indices]]),
                                       speed[indices], course[indices]))
        metrics.update(
            speed_mae_mps=float(np.abs(err_speed).mean()),
            speed_bias_mps=float(err_speed.mean()),
            course_mae_deg=float(np.abs(err_course).mean()),
            first_speed_error_mps=float(err_speed[0]),
            final_speed_error_mps=float(err_speed[-1]),
            map_match_frames=int(results[:, 5].sum()),
        )
        output[name] = metrics
    return {
        "drive": drive.name, "outage_start_s": start, "outage_duration_s": duration,
        "reference": "Paired vehicle GNSS with simulated outage",
        "input_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                         for p in (Path(phone), Path(vehicle), Path(map_path))},
        "tiers": output,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phone", type=Path, default=Path("data/IO-VNBD/S-Vw12.csv"))
    p.add_argument("--vehicle", type=Path, default=Path("data/IO-VNBD/V-Vw12.csv"))
    p.add_argument("--map", type=Path, default=Path("artifacts/maps/worcestershire.graphml.gz"))
    p.add_argument("--start", type=float, default=20)
    p.add_argument("--duration", type=float, default=40)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    torch.set_num_threads(1)
    result = json.dumps(diagnose(a.phone, a.vehicle, a.map, a.start, a.duration), allow_nan=False, indent=2)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(result + "\n", encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()
