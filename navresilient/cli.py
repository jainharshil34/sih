"""
Command-Line Interface (CLI) for Standalone Edge Deployment.

Allows running the NavResilient engine in:
  1. Stdio line-streaming mode (for stdin/stdout pipes and subprocess IPC)
  2. TCP socket daemon mode
  3. UDP datagram daemon mode
  4. CSV file replay mode
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys
import time
from navresilient.server import StandaloneEdgeEngine


def main():
    parser = argparse.ArgumentParser(
        description="NavResilient Edge Engine CLI & Telematics Streaming Daemon"
    )
    parser.add_argument(
        "--mode",
        choices=["stdio", "tcp", "udp", "replay"],
        default="stdio",
        help="Streaming mode: 'stdio' (stdin/stdout pipe), 'tcp' (socket server), 'udp' (datagram), or 'replay' (CSV file)"
    )
    parser.add_argument("--port", type=int, default=9090, help="Port for TCP/UDP server (default: 9090)")
    parser.add_argument("--host", default="127.0.0.1", help="Loopback address for local telemetry")
    parser.add_argument("--replay-csv", help="CSV path for replay mode")
    parser.add_argument("--realtime", action="store_true", help="Throttle replay to 1x real-time speed")
    parser.add_argument("--ref-lat", type=float, default=12.9716, help="Reference origin latitude")
    parser.add_argument("--ref-lon", type=float, default=77.5946, help="Reference origin longitude")
    parser.add_argument("--fs", type=float, default=10.0, help="IMU sampling frequency in Hz")
    parser.add_argument("--map", help="Local offline OSM or GraphML road snapshot")
    parser.add_argument("--velocity-model", type=Path, help="Path to the trained Safetensors velocity model")
    parser.add_argument("--residual-model", type=Path, help="Path to the experimental Safetensors residual model")
    parser.add_argument("--gnss-timeout", type=float, default=1.2, help="Seconds between the last accepted fix and timeout")
    parser.add_argument("--experimental-residual", action="store_true", help="Enable the experimental residual model")
    parser.add_argument("--inference-threads", type=int, default=1, help="CPU threads for the small streaming TCN")
    parser.add_argument("--native-dir", type=Path, help="Directory containing the native SDK library and velocity.bin")
    parser.add_argument("--sensor-profile", choices=["mems", "fog"], default="mems", help="Native IMU noise profile")

    args = parser.parse_args()
    if not 1 <= args.inference_threads <= 16:
        parser.error('Inference threads must be between 1 and 16')
    if not (4 < args.fs <= 1000 and math.isfinite(args.gnss_timeout) and args.gnss_timeout > 0):
        parser.error('Invalid IMU rate or GNSS timeout')
    if not (-89.99 <= args.ref_lat <= 89.99 and -180 <= args.ref_lon <= 180):
        parser.error('Invalid map reference coordinates')
    for path in (args.velocity_model, args.residual_model):
        if path is not None and (not path.is_file() or path.suffix.lower() != '.safetensors'):
            parser.error('Model arguments must point to existing .safetensors files')
    graph = None
    backend = None
    if args.native_dir:
        from navresilient.native_backend import NativeBackend

        if args.velocity_model or args.residual_model or args.experimental_residual:
            parser.error("Native mode loads velocity.bin and uses the shared fusion engine")
        road_map = args.map or (args.native_dir / "roads.nvr.gz" if (args.native_dir / "roads.nvr.gz").is_file() else None)
        try:
            backend = NativeBackend(NativeBackend.default_library(args.native_dir), args.native_dir / "velocity.bin",
                                    road_map, args.sensor_profile, args.gnss_timeout)
            backend.create().close()
        except (OSError, ValueError, AttributeError) as exc:
            parser.error(str(exc))
    else:
        import torch

        torch.set_num_threads(args.inference_threads)
        if args.map:
            from navresilient.mapmatching.graph_loader import OSMGraphLoader

            graph = OSMGraphLoader(ref_lat=args.ref_lat, ref_lon=args.ref_lon)
            graph.load_snapshot(args.map)

    params = {}
    if args.velocity_model:
        params["model_path"] = str(args.velocity_model)
    if args.residual_model:
        params["residual_model_path"] = str(args.residual_model)
    engine = StandaloneEdgeEngine(
        fs_imu=args.fs,
        ref_lat=args.ref_lat,
        ref_lon=args.ref_lon,
        graph_loader=graph,
        gnss_timeout_s=args.gnss_timeout,
        enable_residual=args.experimental_residual,
        native_backend=backend,
        **params,
    )
    if args.velocity_model and not engine.engine.velocity_model.is_fitted:
        parser.error('The specified velocity checkpoint is incompatible with the edge engine')
    if args.experimental_residual and args.residual_model and not engine.engine.residual_engine.is_ready:
        parser.error('The specified residual checkpoint is incompatible with the edge engine')

    if args.mode == "stdio":
        engine.run_stdio_pipe(sys.stdin, sys.stdout)

    elif args.mode == "tcp":
        engine.run_tcp_server(host=args.host, port=args.port)

    elif args.mode == "udp":
        engine.run_udp_server(host=args.host, port=args.port)

    elif args.mode == "replay":
        from navresilient.io_vnbd_loader import load_smartphone_drive
        from navresilient.simulate_gnss_outage import GNSSOutageSimulator

        if not args.replay_csv:
            print("Error: --replay-csv required for replay mode", file=sys.stderr)
            sys.exit(1)

        drive = load_smartphone_drive(args.replay_csv)
        sim = GNSSOutageSimulator(drive, outage_start_s=30.0, outage_duration_s=60.0)
        t_prev = 0.0

        for imu_frame, gnss_fix, is_outage in sim.stream_sensors():
            if args.realtime and t_prev > 0:
                dt = max(0.0, imu_frame.timestamp_s - t_prev)
                time.sleep(dt)
            t_prev = imu_frame.timestamp_s

            if gnss_fix is not None:
                engine.engine.push_gnss(gnss_fix)

            state = engine.engine.push_imu(imu_frame)
            sys.stdout.write(state.to_json() + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
