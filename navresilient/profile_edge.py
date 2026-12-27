"""Measure local edge JSON-line processing with deterministic synthetic sensor input."""

import argparse
import json
import math
import platform
import time
from pathlib import Path

import numpy as np
import torch

from navresilient.server import StandaloneEdgeEngine


def profile(rate, seconds):
    engine = StandaloneEdgeEngine(fs_imu=rate, enable_residual=True)
    engine.process_line(json.dumps(dict(type='GNSS', t=0, lat=52, lon=-2, speed=15, accuracy=2)))
    samples = []
    emitted = 0
    total = round(seconds * rate)
    for i in range(total):
        t = i / rate
        if i == rate:
            engine.process_line(json.dumps(dict(type='GNSS_LOST', t=t)))
        packet = json.dumps(dict(type='IMU', t=t, ax=.12 * math.sin(t), ay=0, az=9.81, gx=0, gy=0, gz=0))
        start = time.perf_counter()
        result = engine.process_line(packet)
        if result is not None:
            result.to_json()
            emitted += 1
        samples.append((time.perf_counter() - start) * 1000)
    budget = 1000 / rate
    return {'input_hz': rate, 'frames': total, 'outputs': emitted, 'dropped': total - emitted,
            'processing_throughput_hz': 1000 * total / sum(samples), 'budget_ms': budget,
            'over_budget': sum(value > budget for value in samples), 'p95_ms': float(np.percentile(samples, 95)),
            'max_ms': max(samples), 'model_flags': {'velocity': result.velocity_model_active,
                                                    'residual': result.residual_model_active}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seconds', type=float, default=8)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    if args.seconds <= 2 or not math.isfinite(args.seconds):
        parser.error('duration must exceed two seconds')
    torch.set_num_threads(1)
    report = json.dumps({'source': 'Synthetic local JSON-line host profile, unpaced, no offline map',
                         'platform': platform.platform(), 'torch': torch.__version__,
                         'rates': [profile(rate, args.seconds) for rate in (10, 200)]}, indent=2)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(report + '\n', encoding='utf-8')
    print(report)


if __name__ == '__main__':
    main()
