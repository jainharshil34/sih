"""Check a private lat,lon route CSV against the exact Android .nvr.gz snapshot."""

import argparse
import csv
import gzip
import json
from pathlib import Path
import struct

import numpy as np
from scipy.spatial import cKDTree


METRES_PER_DEGREE = np.pi * 6378137 / 180
RECORD = struct.Struct(">iiiiB")


def read_roads(path):
    if path.stat().st_size > 2 * 1024 * 1024:
        raise ValueError("Compressed road snapshot exceeds Android's 2 MiB limit")
    with gzip.open(path, "rb") as stream:
        header = stream.read(8)
        if len(header) != 8:
            raise ValueError("Incomplete road snapshot header")
        magic, count = struct.unpack(">4sI", header)
        if magic != b"NVR1" or not 1 <= count <= 60000:
            raise ValueError("Unsupported road snapshot header")
        data = stream.read(count * RECORD.size + 1)
    if len(data) != count * RECORD.size:
        raise ValueError("Invalid road snapshot length")
    records = np.asarray(list(RECORD.iter_unpack(data)))
    if (records[:, 4] > 1).any():
        raise ValueError("Invalid direction flags in road snapshot")
    roads = records[:, :4].reshape(-1, 2, 2) / 1e7
    if (np.abs(roads[..., 0]) >= 90).any() or (np.abs(roads[..., 1]) > 180).any():
        raise ValueError("Invalid coordinates in road snapshot")
    return roads


def read_route(path):
    if path.stat().st_size > 4 * 1024 * 1024:
        raise ValueError("Route CSV exceeds 4 MiB")
    points = []
    with path.open(newline="", encoding="utf-8-sig") as stream:
        rows = csv.DictReader(stream)
        if not {"lat", "lon"}.issubset(rows.fieldnames or ()):
            raise ValueError("Route CSV needs lat and lon columns")
        for n, row in enumerate(rows, 2):
            try:
                lat, lon = float(row["lat"]), float(row["lon"])
                if not (-89.9 < lat < 89.9 and -180 <= lon <= 180):
                    raise ValueError
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid route coordinates at row {n}") from exc
            points.append((lat, lon))
    if len(points) < 2:
        raise ValueError("Supply at least two route points in travel order")
    return np.asarray(points)


def check(route, roads, threshold):
    origin = route[0]
    scale = METRES_PER_DEGREE * np.array([1, np.cos(np.radians(origin[0]))])
    local_route = (route - origin) * scale
    if np.max(np.abs(local_route)) > 100_000:
        raise ValueError("Use a local route within 100 km of its start")
    segments = (roads - origin) * scale
    starts = segments[:, 0]
    delta = segments[:, 1] - starts
    length2 = (delta ** 2).sum(axis=1)
    usable = length2 >= .01  # Same minimum segment length as Android matching.
    starts, delta, length2 = starts[usable], delta[usable], length2[usable]
    if not len(starts):
        raise ValueError("Snapshot has no usable road segments")
    centres = starts + delta / 2
    tree = cKDTree(centres)
    max_half = np.sqrt(length2.max()) / 2
    cumulative = np.r_[0, np.cumsum(np.linalg.norm(np.diff(local_route, axis=0), axis=1))]
    if not 0 < cumulative[-1] <= 100_000:
        raise ValueError("Route length must be greater than zero and at most 100 km")
    distance = np.linspace(0, cumulative[-1], int(np.ceil(cumulative[-1] / 5)) + 1)
    samples = np.column_stack([np.interp(distance, cumulative, col) for col in local_route.T])

    def nearest(point, candidate):
        offset = point - starts[candidate]
        span = delta[candidate]
        fraction = np.clip((offset * span).sum(axis=-1) / length2[candidate], 0, 1)
        return np.linalg.norm(offset - np.asarray(fraction)[..., None] * span, axis=-1)

    _, seed = tree.query(samples)
    upper = np.linalg.norm(samples - centres[seed], axis=1)
    offsets = []
    for point, bound in zip(samples, upper):
        # A segment closer than the seed's midpoint must have a midpoint inside this radius.
        candidates = tree.query_ball_point(point, bound + max_half + 1e-6)
        offsets.append(float(nearest(point, candidates).min()))
    offsets = np.asarray(offsets)
    return {"route_distance_m": round(float(distance[-1]), 2), "samples": len(samples),
            "road_segments": len(starts), "threshold_m": threshold,
            "outside_samples": int(np.count_nonzero(offsets > threshold)),
            "worst_offset_m": round(float(offsets.max()), 2)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--route", required=True, type=Path)
    parser.add_argument("--map", required=True, type=Path)
    parser.add_argument("--threshold-m", type=float, default=25)
    args = parser.parse_args()
    if not 0 < args.threshold_m <= 25:
        parser.error("Threshold must be above 0 and at most Android's 25 m matching radius")
    try:
        report = check(read_route(args.route), read_roads(args.map), args.threshold_m)
    except (OSError, EOFError, ValueError, csv.Error) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2))
    if report["outside_samples"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
