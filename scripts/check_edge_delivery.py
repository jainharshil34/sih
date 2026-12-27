"""Pace sensor packets through the installed edge CLI and measure emitted positions."""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from queue import Queue, Empty
import subprocess
import sys
import threading
import time

import numpy as np


def wait_until(deadline):
    while (remaining := deadline - time.perf_counter()) > 0:
        if remaining > .001:
            time.sleep(remaining - .0007)


def synthetic(rate, seconds, lat=52.23328, lon=-2.138977, cycle=15, aided=5):
    count = round(rate * seconds)
    for i in range(count):
        t = 1 + i / rate
        phase = i % (cycle * rate)
        if phase < aided * rate and phase % rate == 0:
            yield t, {"type": "GNSS", "timestamp_s": t, "latitude": lat, "longitude": lon,
                      "speed_mps": 0, "heading_deg": 20, "accuracy_m": 2}
        if phase == aided * rate:
            yield t, {"type": "GNSS_LOST", "timestamp_s": t}
        yield t, {"type": "IMU", "timestamp_s": t, "ax": .13 * math.sin(t), "ay": 0, "az": 9.81,
                  "gx": 0, "gy": 0, "gz": 0}


def captured(path):
    last = -math.inf
    with path.open(encoding="utf-8") as stream:
        for i, line in enumerate(stream, 1):
            row = json.loads(line)
            t = row.get("timestamp_s")
            if not isinstance(t, (int, float)) or not math.isfinite(t) or t < last:
                raise ValueError(f"Expected ordered timestamp_s at line {i}")
            last = t
            yield t, row


def check(rate, packets, map_path=None, ref_lat=52.23328, ref_lon=-2.138977, native_dir=None):
    command = [sys.executable, "-B", "-m", "navresilient.cli", "--mode", "stdio", "--fs", str(rate)]
    if native_dir:
        command += ["--native-dir", str(native_dir)]
    if map_path is not None:
        command += ["--map", str(map_path), "--ref-lat", str(ref_lat), "--ref-lon", str(ref_lon)]
    incoming = Queue()
    sent = {}

    def read_stdout(proc):
        for raw in proc.stdout:
            try:
                item = json.loads(raw)
            except ValueError as exc:
                incoming.put(exc)
                return
            incoming.put((time.perf_counter(), item))

    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                          encoding="utf-8", bufsize=1) as proc:
        reader = threading.Thread(target=read_stdout, args=(proc,), daemon=True)
        reader.start()
        try:
            # A non-position initialization packet warms the CLI before timing.
            warmup = {"type": "IMU", "timestamp_s": 0, "ax": 0, "ay": 0, "az": 9.81, "gx": 0, "gy": 0, "gz": 0}
            proc.stdin.write(json.dumps(warmup) + "\n")
            proc.stdin.flush()
            try:
                warmed = incoming.get(timeout=25)
            except Empty as exc:
                raise RuntimeError("The edge CLI did not emit its warmup position") from exc
            if isinstance(warmed, Exception):
                raise warmed
            anchor = time.perf_counter()
            first = None
            for timestamp, packet in packets:
                if first is None:
                    first = timestamp
                    if first <= 0:
                        # Keep the warmup timestamp below every capture packet.
                        time_offset = 1.0
                    else:
                        time_offset = 0.0
                if time_offset:
                    packet = {**packet, "timestamp_s": timestamp + time_offset}
                scheduled = anchor + timestamp - first
                wait_until(scheduled)
                if packet.get("type") == "IMU":
                    key = packet["timestamp_s"]
                    if key in sent:
                        raise ValueError("Duplicate IMU timestamp")
                    sent[key] = (scheduled, time.perf_counter())
                proc.stdin.write(json.dumps(packet, separators=(",", ":"), allow_nan=False) + "\n")
                proc.stdin.flush()
            proc.stdin.close()
            if proc.wait(timeout=25):
                raise RuntimeError(f"Edge CLI failed with exit code {proc.returncode}")
            reader.join(timeout=5)
        finally:
            if proc.poll() is None:
                proc.kill()
    completed = []
    by_mode = defaultdict(list)
    seen = set()
    while not incoming.empty():
        item = incoming.get_nowait()
        if isinstance(item, Exception):
            raise item
        received, state = item
        t = state["timestamp_s"]
        if t not in sent or t in seen:
            raise RuntimeError("Unexpected or duplicate CLI position timestamp")
        seen.add(t)
        scheduled, submitted = sent[t]
        completed.append(((received - scheduled) * 1000, (received - submitted) * 1000))
        mode = state["status"]
        by_mode[mode].append(completed[-1][0])
    if not sent or not completed:
        raise RuntimeError("No IMU frames or emitted positions")
    data = np.asarray(completed)
    budget = 1000 / rate
    elapsed = max(s for s, _ in sent.values()) - min(s for s, _ in sent.values())
    submitted_times = [sent[t][1] - sent[t][0] for t in sent]
    return {
        "requested_input_hz": rate, "scheduled_input_hz": (len(sent) - 1) / elapsed if elapsed > 0 else None,
        "frames": len(sent), "positions": len(completed), "dropped": len(sent) - len(completed),
        "deadline_ms": budget, "late_positions": int(np.count_nonzero(data[:, 0] > budget)),
        "schedule_to_position_p95_ms": float(np.percentile(data[:, 0], 95)),
        "schedule_to_position_p99_ms": float(np.percentile(data[:, 0], 99)),
        "submission_to_position_p95_ms": float(np.percentile(data[:, 1], 95)),
        "submission_to_position_p99_ms": float(np.percentile(data[:, 1], 99)),
        "schedule_to_submission_p99_ms": float(np.percentile(submitted_times, 99) * 1000),
        "schedule_to_position_max_ms": float(data[:, 0].max()),
        "states": {mode: len(values) for mode, values in by_mode.items()},
        "deadlines_by_state": {mode: {"late": int(np.count_nonzero(np.asarray(values) > budget)),
                                      "p99_ms": float(np.percentile(values, 99))}
                               for mode, values in by_mode.items()},
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rate", type=int, default=200)
    p.add_argument("--seconds", type=int, default=10)
    p.add_argument("--input", type=Path, help="JSONL captured from a real sensor, with timestamp_s")
    p.add_argument("--map", type=Path)
    p.add_argument("--native-dir", type=Path)
    p.add_argument("--ref-lat", type=float, default=52.23328)
    p.add_argument("--ref-lon", type=float, default=-2.138977)
    p.add_argument("--out", type=Path)
    p.add_argument("--require-deadlines", action="store_true")
    args = p.parse_args()
    if not 5 <= args.rate <= 1000 or args.seconds < 3:
        p.error("Use 5–1000 Hz and a synthetic duration of at least three seconds")
    packets = captured(args.input) if args.input else synthetic(args.rate, args.seconds, args.ref_lat, args.ref_lon)
    report = check(args.rate, packets, args.map, args.ref_lat, args.ref_lon, args.native_dir)
    report.update(source="captured sensor replay" if args.input else "synthetic host playback",
                  offline_map=bool(args.map or (args.native_dir and (args.native_dir / "roads.nvr.gz").is_file())),
                  backend="native" if args.native_dir else "python")
    result = json.dumps(report, indent=2, allow_nan=False)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(result + "\n", encoding="utf-8")
    print(result)
    if report["dropped"] or (args.require_deadlines and report["late_positions"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
