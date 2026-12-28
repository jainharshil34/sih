"""Fit acceleration and stop heads on the existing IO-VNBD training drives."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from safetensors.torch import load_file, save_file
import torch
from torch import nn
from torch.nn import functional as F

from navresilient.calibration import AutoCalibrator
from navresilient.io_vnbd_loader import load_smartphone_drive, load_vehicle_drive
from navresilient.models.tcn_velocity import TCNVelocityNet, extract_imu_windows
from navresilient.train_master import drive_paths


def labels(paths):
    phone, vehicle = paths
    drive = load_smartphone_drive(phone)
    speed = load_vehicle_drive(vehicle, sample_times=drive.t_s) if vehicle.is_file() else drive.gps_speed_mps
    warm = drive.t_s < 10
    if np.count_nonzero(warm) < 15 or warm.all():
        raise ValueError(f"Insufficient calibration data for {phone.name}")
    calibrator = AutoCalibrator(fs=drive.fs)
    calibrator.calibrate(drive.acc_raw[warm], drive.gyro[warm], drive.gps_speed_mps[warm], drive.gps_course_rad[warm])
    acc, gyro = zip(*(calibrator.transform_to_vehicle_frame(a, w) for a, w in zip(drive.acc_raw[~warm], drive.gyro[~warm])))
    windows, ends = extract_imu_windows(np.asarray(acc), np.asarray(gyro), drive.fs)
    if windows.shape[-1] != 20:
        raise ValueError(f"Expected 10 Hz smartphone input for {phone.name}")
    speed, t = speed[~warm], drive.t_s[~warm]
    lag = round(drive.fs * .6)
    recent = np.stack([speed[ends - i] for i in range(lag + 1)], axis=1)
    duration = t[ends] - t[ends - lag]
    acceleration = (recent[:, 0] - recent[:, -1]) / duration
    # Keep clear stops and clear sustained motion. Transition windows have no stop label.
    stationary = np.where(recent.max(1) < .32, 1, np.where(recent.min(1) > .9, 0, -1))
    valid = np.isfinite(recent).all(1) & (recent.min(1) >= 0) & (duration > .4) & (np.abs(acceleration) < 10)
    return windows[valid], acceleration[valid], stationary[valid]


def train(data, ids, holdout, weights, out):
    if holdout in ids or len(set(ids)) != len(ids):
        raise ValueError("Training and holdout drives must be distinct")
    torch.manual_seed(0)
    torch.set_num_threads(1)
    model = TCNVelocityNet().eval()
    model.load_state_dict(load_file(weights))

    def features(split):
        parts = [labels(drive_paths(data, drive)) for drive in split]
        x, a, s = (np.concatenate([part[i] for part in parts]) for i in range(3))
        with torch.no_grad():
            x = model.pool(model.tcn(torch.from_numpy(x))).squeeze(-1)
        return x, torch.as_tensor(a, dtype=torch.float32), torch.as_tensor(s, dtype=torch.float32)

    x, acceleration, stationary = features(ids)
    known = stationary != -1
    positives = int((stationary == 1).sum())
    has_stop_supervision = 0 < positives < int(known.sum())
    names = ("head_acc", "head_stop") if has_stop_supervision else ("head_acc",)
    heads = nn.ModuleDict({name: nn.Sequential(nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 1)) for name in names})
    positive_weight = torch.tensor(min(12., (int(known.sum()) - positives) / max(1, positives)))
    optimizer = torch.optim.AdamW(heads.parameters(), lr=.003)
    for _ in range(35):
        for batch in torch.randperm(len(x)).split(128):
            optimizer.zero_grad()
            stop_batch = batch[known[batch]]
            loss = F.smooth_l1_loss(heads["head_acc"](x[batch]).squeeze(1), acceleration[batch])
            if has_stop_supervision and len(stop_batch):
                loss += F.binary_cross_entropy_with_logits(heads["head_stop"](x[stop_batch]).squeeze(1),
                                                           stationary[stop_batch], pos_weight=positive_weight)
            loss.backward()
            optimizer.step()
    tx, ta, ts = features([holdout])
    with torch.no_grad():
        err = (heads["head_acc"](tx).squeeze(1) - ta).abs().mean().item()
        true_stop = ts == 1
        predicted = ((heads["head_stop"](tx).squeeze(1).sigmoid() > .85) & (ts >= 0)
                     if has_stop_supervision else None)
    report = {"train_drives": ids, "held_out_drive": holdout, "train_windows": len(x), "train_stop_windows": positives,
              "held_out_acceleration_mae_mps2": err, "held_out_true_stop_windows": int(true_stop.sum()),
              "trained_stop_head": has_stop_supervision,
              "held_out_predicted_stop_windows": int(predicted.sum()) if predicted is not None else None,
              "held_out_true_positive_windows": int((predicted & true_stop).sum()) if predicted is not None else None,
              "labels": "Trailing 0.6 s speed change and sustained low speed from paired speed or smartphone GNSS proxy",
              "base_model_sha256": hashlib.sha256(weights.read_bytes()).hexdigest()}
    out.parent.mkdir(parents=True, exist_ok=True)
    save_file(heads.state_dict(), out, metadata={"base_model_sha256": report["base_model_sha256"]})
    out.with_suffix(".json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/IO-VNBD"))
    parser.add_argument("--train", nargs="+", default=["Vw10", "Vta10", "Vta12"])
    parser.add_argument("--holdout", default="Vw12")
    parser.add_argument("--weights", type=Path, default=Path("artifacts/models/tcn_velocity.safetensors"))
    parser.add_argument("--out", type=Path, default=Path("build/native/motion_heads.safetensors"))
    args = parser.parse_args()
    print(json.dumps(train(args.data, args.train, args.holdout, args.weights, args.out), indent=2))


if __name__ == "__main__":
    main()
