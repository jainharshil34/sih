"""Summarize a NavResilient Android capture locally without printing coordinates."""

import argparse
from collections import Counter
import json
from pathlib import Path


MODES = {"WAITING_FOR_GNSS", "GNSS_AIDED", "DEAD_RECKONING", "RECOVERING"}


def summarize(path):
    if path.stat().st_size > 8 * 1024 * 1024:
        raise ValueError("Capture exceeds 8 MiB")
    modes = Counter()
    transitions = Counter()
    counts = Counter()
    previous_mode = None
    previous_step = first_step = None
    max_gap = late = 0
    last = -1
    end = None
    with path.open(encoding="utf-8") as stream:
        header = json.loads(stream.readline())
        if header.get("type") != "header" or header.get("schema") != "navresilient-field-v1":
            raise ValueError("Unrecognized capture schema")
        for index, line in enumerate(stream, 2):
            row = json.loads(line)
            kind = row.get("type")
            if end is not None:
                raise ValueError(f"Unexpected record after footer at line {index}")
            if kind == "end":
                end = row.get("reason")
                if end not in {"stopped", "queue_limit", "file_limit"}:
                    raise ValueError("Unrecognized capture footer")
                continue
            elapsed = row.get("elapsed_ms")
            if type(elapsed) is not int or elapsed < 0 or elapsed < last:
                raise ValueError(f"Expected monotonic elapsed_ms at line {index}")
            last = elapsed
            if kind == "gnss":
                counts["fixes"] += 1
                counts["accepted_fixes"] += row.get("accepted") is True
            if kind == "imu_gap":
                counts["imu_gaps"] += 1
                previous_mode = None
            if kind == "imu":
                counts["imu_samples"] += 1
            if kind != "step":
                continue
            mode = row.get("mode")
            if mode not in MODES:
                raise ValueError(f"Unrecognized navigation mode at line {index}")
            modes[mode] += 1
            if previous_mode and mode != previous_mode:
                transitions[f"{previous_mode}_to_{mode}"] += 1
            previous_mode = mode
            if previous_step is None:
                first_step = elapsed
            else:
                gap = elapsed - previous_step
                max_gap = max(max_gap, gap)
                late += gap >= 200
            previous_step = elapsed
    span = (previous_step - first_step) if first_step is not None else 0
    steps = sum(modes.values())
    return {"end_reason": end, "steps": steps, "mode_frames": modes, "transitions": transitions,
            "fixes": counts["fixes"], "accepted_fixes": counts["accepted_fixes"],
            "imu_gaps": counts["imu_gaps"], "imu_samples": counts["imu_samples"], "step_intervals_at_least_200ms": late,
            "max_step_interval_ms": max_gap, "mean_step_hz": (steps - 1) * 1000 / span if span else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    args = parser.parse_args()
    try:
        report = summarize(args.capture)
    except (OSError, ValueError, TypeError, AttributeError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2))
    if report["end_reason"] != "stopped" or report["steps"] < 2:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
