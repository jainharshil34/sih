"""Score native Android navigation logic on held-out IMU and paired GNSS data using a JVM."""

import argparse
from dataclasses import replace
import csv
import io
import json
from pathlib import Path
import struct
import subprocess

import numpy as np

from navresilient.evaluate import graph_origin_xy, score
from navresilient.io_vnbd_loader import latlon_to_enu, load_smartphone_drive, load_vehicle_gnss_reference
from navresilient.simulate_gnss_outage import GNSSOutageSimulator
from scripts.prepare_android import export_map
from scripts.diagnose_outage import drift_breakdown


def run(args):
    drive = load_smartphone_drive(args.phone)
    if not 0 < args.start < args.start + args.duration < drive.t_s[-1]:
        raise ValueError("Outage must fit inside recording")
    (lat, lon), (fix_lat, fix_lon, speed, course) = load_vehicle_gnss_reference(args.vehicle, drive.t_s)
    east, north = latlon_to_enu(lat, lon)
    drive = replace(drive, lat=lat, lon=lon, x_east_m=east, y_north_m=north, gnss_lat=fix_lat, gnss_lon=fix_lon,
                    gps_speed_mps=speed, gps_course_rad=course, gnss_fresh=None)
    stream = list(GNSSOutageSimulator(drive, args.start, args.duration).stream_sensors())
    road_asset = args.work / "assets/roads.nvr.gz"
    if args.map:
        road_asset = args.work / "imported.nvr.gz"
        export_map(args.map, road_asset)
    packets = args.work / "replay.bin"
    with packets.open("wb") as out:
        out.write(struct.pack(">i", len(stream)))
        for i, (imu, gnss, _) in enumerate(stream):
            mag = drive.mag[i] if drive.mag is not None else np.zeros(3)
            out.write(struct.pack(">d12f?", imu.timestamp_s, *drive.acc_raw[i], *drive.gyro[i],
                                  *drive.gravity[i], *mag, gnss is not None))
            if gnss is not None:
                out.write(struct.pack(">4d", gnss.latitude, gnss.longitude,
                                      gnss.speed_mps, np.radians(gnss.heading_deg)))
    command = ["java", "-cp", str(args.work / "classes"), "org.navresilient.core.Replay",
               str(args.work / "assets/velocity.bin"), str(road_asset), str(packets)]
    rows = list(csv.reader(io.StringIO(subprocess.check_output(command, text=True))))
    if len(rows) != len(stream):
        raise RuntimeError("Native replay did not emit one row per input")
    hidden = np.array([x[2] for x in stream], dtype=bool)
    xy = np.array([graph_origin_xy(float(row[1]), float(row[2]), drive) for row in rows])
    report = score(xy[hidden, 0], xy[hidden, 1], east[hidden], north[hidden])
    report.pop("err")
    report.update(drift_breakdown(xy[hidden], np.column_stack([east[hidden], north[hidden]]),
                                  speed[hidden], course[hidden]))
    estimates = np.array([[float(row[7]), float(row[8])] for row, mask in zip(rows, hidden) if mask])
    speed_error = estimates[:, 0] - speed[hidden]
    heading_error = np.degrees(np.angle(np.exp(1j * (estimates[:, 1] - course[hidden]))))
    report.update(drive=drive.name, outage_start_s=args.start, outage_duration_s=args.duration,
                  android_core_jvm=True, physical_phone=False, frames=len(rows),
                  p95_host_inference_ms=float(np.percentile([int(row[6]) for row in rows], 95)) / 1000,
                  ai_outage_frames=sum(row[4] == "true" for row, mask in zip(rows, hidden) if mask),
                  mapped_outage_frames=sum(row[5] == "true" for row, mask in zip(rows, hidden) if mask),
                  speed_bias_mps=float(speed_error.mean()), speed_mae_mps=float(np.abs(speed_error).mean()),
                  course_mae_deg=float(np.abs(heading_error).mean()),
                  reference="Paired vehicle GNSS; withheld during blackout")
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phone", type=Path, default=Path("data/IO-VNBD/S-Vw12.csv"))
    p.add_argument("--vehicle", type=Path, default=Path("data/IO-VNBD/V-Vw12.csv"))
    p.add_argument("--work", type=Path, default=Path("build/android-check"))
    p.add_argument("--map", type=Path, help="Independent map to use instead of the bundled snapshot")
    p.add_argument("--start", type=float, default=20)
    p.add_argument("--duration", type=float, default=40)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    result = json.dumps(run(a), indent=2, allow_nan=False)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(result + "\n", encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()
