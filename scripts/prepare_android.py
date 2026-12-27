"""Export the verified TCN weights and a local OSM snapshot for Android."""

import argparse
import gzip
import hashlib
import json
import struct
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, safe_open

from navresilient.mapmatching.graph_loader import OSMGraphLoader
from navresilient.models.tcn_velocity import TCNVelocityNet


def export(output: Path, weights: Path, map_path: Path, motion_heads=None):
    output.mkdir(parents=True, exist_ok=True)
    net = TCNVelocityNet().eval()
    net.load_state_dict(load_file(weights))
    tensors = net.state_dict()
    names = []
    for i in range(3):
        for n in (1, 2):
            names.extend(f"tcn.{i}.conv{n}.{k}" for k in ("weight", "bias"))
            names.extend(f"tcn.{i}.bn{n}.{k}" for k in ("weight", "bias", "running_mean", "running_var"))
        if i == 0:
            names.extend(f"tcn.0.shortcut.{k}" for k in ("weight", "bias"))
    heads = ["head_vel", "head_var"]
    if motion_heads:
        with safe_open(motion_heads, framework="pt") as source:
            meta = source.metadata() or {}
            if meta.get("base_model_sha256") != hashlib.sha256(weights.read_bytes()).hexdigest():
                raise ValueError("Motion heads were trained against different features")
        motion = load_file(motion_heads)
        tensors.update(motion)
        heads += ["head_acc"]
        if "head_stop.0.weight" in motion:
            heads += ["head_stop"]
    for head in heads:
        for i in (0, 2):
            names.extend(f"{head}.{i}.{k}" for k in ("weight", "bias"))
    with (output / "velocity.bin").open("wb") as out:
        out.write(b"NVT2" if motion_heads else b"NVT1")
        for name in names:
            out.write(tensors[name].numpy().astype(">f4").tobytes())

    export_map(map_path, output / "roads.nvr.gz")

    windows = np.random.default_rng(42).normal(size=(3, 6, 20)).astype(np.float32)
    with torch.inference_mode():
        speed, logvar = net(torch.from_numpy(windows))
    proof = {"windows": windows.tolist(), "speed": speed[:, 0].tolist(), "logvar": logvar[:, 0].tolist()}
    (output.parent / "velocity_parity.json").write_text(json.dumps(proof), encoding="utf-8")
    return proof


def export_map(map_path: Path, output: Path):
    # The binary holds coordinates in a portable, non-executable format.
    graph = OSMGraphLoader(ref_lat=0, ref_lon=0)
    graph.load_snapshot(str(map_path))
    if not 0 < len(graph.edges) <= 60000:
        raise ValueError("Android road snapshots must contain 1–60,000 directed segments")
    output.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(output, "wb") as out:
        out.write(struct.pack(">4sI", b"NVR1", len(graph.edges)))
        for road in graph.edges:
            a = graph.enu_to_latlon(*road.p1)
            b = graph.enu_to_latlon(*road.p2)
            out.write(struct.pack(">iiii?", *(round(v * 1e7) for v in (*a, *b)), road.one_way))

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("build/android/assets"))
    parser.add_argument("--weights", type=Path, default=Path("artifacts/models/tcn_velocity.safetensors"))
    parser.add_argument("--map", type=Path, default=Path("artifacts/maps/worcestershire.graphml.gz"))
    parser.add_argument("--map-only", type=Path, help="Write an importable .nvr.gz offline map snapshot")
    parser.add_argument("--motion-heads", type=Path, help="Optional trained acceleration and stop heads for the native engine")
    args = parser.parse_args()
    if args.map_only:
        export_map(args.map, args.map_only)
    else:
        export(args.out, args.weights, args.map, args.motion_heads)


if __name__ == "__main__":
    main()
