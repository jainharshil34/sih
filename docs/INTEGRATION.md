# NavResilient edge integration

The supported local transports are standard I/O JSON Lines, loopback TCP JSON Lines, and loopback UDP with one JSON object per datagram. A TCP connection or UDP source address and port has its own estimator. UDP sessions expire after 30 seconds of inactivity. These are local development interfaces. Use an authenticated, device-isolating adapter for remote producers.

```text
{"type":"GNSS","timestamp_s":0,"latitude":52.23,"longitude":-2.13,"altitude_m":100,"speed_mps":10,"heading_deg":0,"accuracy_m":2}
{"type":"IMU","timestamp_s":0,"ax_mps2":0,"ay_mps2":0,"az_mps2":9.81,"gx_rads":0,"gy_rads":0,"gz_rads":0}
{"type":"GNSS_LOST","timestamp_s":1}
{"type":"IMU","timestamp_s":1,"ax_mps2":0,"ay_mps2":0,"az_mps2":9.81,"gx_rads":0,"gy_rads":0,"gz_rads":0}
```

Use a single monotonic clock in seconds. GNSS and IMU may share a timestamp, and consecutive IMU samples must advance. If supplied, provide all three magnetometer components in microtesla. GNSS course uses degrees clockwise from true north. Record the accelerometer’s gravity convention and mounting frame. Malformed, oversize and out-of-order frames are dropped. Each valid IMU observation emits one state after processing.

`status` reports initialization, lock, inertial navigation or accepted reacquisition. `pos_uncertainty_1sigma_m` and `uncertainty_pct` describe model uncertainty. `drift_pct` is null in the live stream. The offline scorer measures drift from reference data. Model-active flags indicate that the model is available to the configured pipeline, and gating can still suppress an individual update.

The dashboard HTTP server serves static assets and the explicit `/api/benchmark` report. Inference and drive data are accessed through the engine and local files.
