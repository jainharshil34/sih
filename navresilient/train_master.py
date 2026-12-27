"""Train both navigation models with an explicit, drive-level holdout."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file
from torch.utils.data import DataLoader, TensorDataset

from navresilient.ai_fusion_residual import AIResidualDriftNet, build_residual_training_data, save_residual_checkpoint
from navresilient.calibration import AutoCalibrator
from navresilient.io_vnbd_loader import IO_VNBD_REVISION, load_smartphone_drive, load_vehicle_drive
from navresilient.models.tcn_velocity import TCNVelocityNet
from navresilient.velocity_estimator import prepare_dataset


def drive_paths(root, drive_id):
    smartphone = root / "S-Dataset" if (root / "S-Dataset").is_dir() else root
    vehicle = root / "V-Dataset" if (root / "V-Dataset").is_dir() else root
    return smartphone / f"S-{drive_id}.csv", vehicle / f"V-{drive_id}.csv"


def velocity_data(paths):
    s_path, v_path = paths
    drive = load_smartphone_drive(s_path)
    paired = v_path.is_file()
    speed = load_vehicle_drive(v_path, sample_times=drive.t_s) if paired else drive.gps_speed_mps
    warmup = drive.t_s < 10.0
    if warmup.all() or warmup.sum() < 15:
        raise ValueError("At least 10 seconds of calibration and subsequent samples are required")
    cal = AutoCalibrator(fs=drive.fs)
    cal.calibrate(drive.acc_raw[warmup], drive.gyro[warmup], drive.gps_speed_mps[warmup], drive.gps_course_rad[warmup])
    acc, gyro = zip(*(cal.transform_to_vehicle_frame(a, w) for a, w in zip(drive.acc_raw[~warmup], drive.gyro[~warmup])))
    x, y = prepare_dataset(np.array(acc), np.array(gyro), speed[~warmup], fs=drive.fs)
    return x, y[:, None], "paired vehicle speed" if paired else "smartphone GNSS speed proxy"


def train(model, x, y, epochs, loss):
    loader = DataLoader(TensorDataset(torch.from_numpy(x.astype(np.float32)), torch.from_numpy(y.astype(np.float32))),
                        batch_size=64, shuffle=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    for _ in range(epochs):
        for bx, by in loader:
            optimizer.zero_grad()
            error = loss(model(bx), by)
            error.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
    return model.eval()


def fit_models(root, train_ids, test_id, output, epochs=25, seed=0):
    if not train_ids or test_id in train_ids or len(set(train_ids)) != len(train_ids) or epochs < 1:
        raise ValueError("Training and holdout drives must be distinct, and epochs must be positive")
    train_ids = list(train_ids)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    root, output = Path(root), Path(output)
    training = [drive_paths(root, id_) for id_ in train_ids]
    testing = drive_paths(root, test_id)
    if {hashlib.sha256(s.read_bytes()).digest() for s, _ in training} & {hashlib.sha256(testing[0].read_bytes()).digest()}:
        raise ValueError("The holdout recording duplicates a training recording")

    velocity_sets = [velocity_data(p) for p in training]
    x, y = (np.concatenate([entry[i] for entry in velocity_sets]) for i in range(2))
    xt, yt, test_label = velocity_data(testing)
    if not len(x) or not len(xt):
        raise ValueError("No eligible velocity windows")
    velocity = train(TCNVelocityNet(), x, y, epochs,
                     lambda out, label: (0.5 * ((label - out[0]).square() * torch.exp(-out[1]) + out[1])).mean())
    with torch.inference_mode():
        v_error = velocity(torch.from_numpy(xt.astype(np.float32)))[0].numpy() - yt

    residual_sets = [build_residual_training_data(s, v) for s, v in training]
    rx, ry = (np.concatenate([entry[i] for entry in residual_sets]) for i in range(2))
    rxt, ryt = build_residual_training_data(*testing)
    if not len(rx) or not len(rxt):
        raise ValueError("No eligible residual windows")
    mean = rx.mean(axis=(0, 2))
    std = rx.std(axis=(0, 2)) + 1e-6
    target_mean, target_std = ry.mean(axis=0), ry.std(axis=0) + 1e-6
    normalize = lambda frames: (frames - mean[None, :, None]) / std[None, :, None]
    residual = train(AIResidualDriftNet(), normalize(rx), (ry - target_mean) / target_std,
                     epochs, torch.nn.functional.smooth_l1_loss)
    with torch.inference_mode():
        residual_error = residual(torch.from_numpy(normalize(rxt).astype(np.float32))).numpy() * target_std + target_mean - ryt

    output.mkdir(parents=True, exist_ok=True)
    save_file(velocity.state_dict(), output / "tcn_velocity.safetensors")
    save_residual_checkpoint({"model_state_dict": residual.state_dict(), "feat_mean": mean, "feat_std": std,
                              "target_mean": target_mean, "target_std": target_std},
                             output / "ai_residual_net.safetensors")
    inputs = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for pair in training + [testing] for p in pair if p.is_file()}
    report = {"dataset_revision": IO_VNBD_REVISION, "train_drives": train_ids, "held_out_drive": test_id,
              "input_sha256": inputs, "seed": seed, "epochs": epochs,
              "velocity_train_labels": {i: d[2] for i, d in zip(train_ids, velocity_sets)},
              "velocity_test_label": test_label, "velocity_test_mae_mps": float(np.abs(v_error).mean()),
              "velocity_test_rmse_mps": float(np.sqrt((v_error ** 2).mean())),
              "residual_test_mae_dx_dy_dv": np.abs(residual_error).mean(axis=0).tolist(),
              "model_sha256": {name: hashlib.sha256((output / name).read_bytes()).hexdigest()
                               for name in ("tcn_velocity.safetensors", "ai_residual_net.safetensors")}}
    (output / "training_report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/IO-VNBD")
    parser.add_argument("--train", nargs="+", required=True)
    parser.add_argument("--holdout", required=True)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="artifacts/models")
    args = parser.parse_args()
    print(json.dumps(fit_models(args.data, args.train, args.holdout, args.out, args.epochs, args.seed), indent=2))


if __name__ == "__main__":
    main()
