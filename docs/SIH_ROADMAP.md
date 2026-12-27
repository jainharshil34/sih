# SIH26168 engineering roadmap

For the current Android and edge deliverables, newer benchmarks, and release gates, see [SIH deliverables and acceptance](SIH_DELIVERABLES.md). The [field-test handoff](FIELD_TEST.md) sequences the first physical checks and identifies the signed APK. The figures below describe the earlier audit baseline.

The demo has a local launch path, an offline road snapshot, two trained weight files, and reproducible IO-VNBD evidence. Use the new [40-second](../figures/verified/metrics_S-Vw12.json) and [15-second](../figures/verified/short/metrics_S-Vw12.json) holdout reports and their corresponding trajectory plots. The holdout is excluded from training. Paired vehicle GNSS supplies a position reference and simulated 1 Hz aiding outside the outage. This evidence cannot establish lane-level accuracy.

| S-Vw12 paired replay | Reference distance | AI UKF + offline map | Full engine with residual |
|---|---:|---:|---:|
| 15-second outage | 399.95 m | 7.94% | 32.04% |
| 40-second outage | 1,013.98 m | 17.14% | 30.69% |

The residual model made both evaluated windows worse. Treat it as experimental. The shorter map-only result meets the drift percentage on that window. The longer window misses the target and the full engine misses both. These two windows share the same drive. Freeze them for regression work and use fresh drives to validate any model choice. The [phone-fixes replay](../figures/verified/phone-fixes/metrics_S-Vw12.json) separately records the effect of the phone's sparse fixes, which put the estimator in dead reckoning before the scheduled blackout.

| Order | SIH capability | Next deliverable and acceptance check |
|---|---|---|
| 1 | Position during blackout | Freeze the evaluated drive as a regression case and choose fresh drive, vehicle and mount groups for final evaluation. Add independent position reference where possible. Cover 50 m and approximately 1 km outages, curved roads, ramps, tunnels, parking and stops. Publish endpoint error, RMSE, maximum error, distance and pass rate. Eligible cases must meet the SIH `<10%` target. |
| 2 | Phone alignment, speed and vibration | Collect calibrated mount changes, stops, potholes, braking and constant-speed runs. Validate pitch, roll and yaw separately and measure forward-speed error against synchronized vehicle labels. Use CAN/wheel speed only as a training or reference signal. During inference confirm the model uses phone IMU and permitted GNSS observations. |
| 3 | Offline map matching and AI fusion | Compare UKF, velocity model, residual correction and independent map constraints on identical inputs. Measure cross-track error on turns, adjacent carriageways and missing-map sections. Require a measurable improvement over the baseline on fresh holdouts before enabling a model by default for field use. |
| 4 | Smooth GNSS loss and recovery | Validate receiver-provided loss events and silence-based detection separately. Measure delay to outage, delay to accepted recovery, and largest display/estimate jump. Test multipath, delayed and out-of-order fixes, and a long blackout with an estimate far from the first good returning fix. Add corroborated reacquisition if the filter cannot recover safely. |
| 5 | High-rate external IMU | Feed native FOG timestamps and SI units using a local recorder or hardware adapter. Measure sustained sample-to-output processing on the intended hardware at approximately 200 Hz with GNSS, map constraints and both models enabled. Record p95/p99, late deadlines, long-run overruns and dropped frames. The [synthetic host profile](../figures/verified/edge_host_profile.json) is a local throughput check. |
| 6 | Smartphone runtime and interface | Export and compare numerical outputs with the Python weights, then integrate native IMU, GNSS and compass streams. Verify sustained 10 Hz position output in airplane mode, background or suspend recovery, offline maps, functional permissions and smooth vehicle-marker updates on physical devices. This is a separate product deliverable. |
| 7 | Demo and release | Rehearse the recorded replay and measured engine benchmark independently. Ship the fixed snapshot, model/input hashes, position plots, recorded hardware checks and a one-command launch. Confirm rights for location traces before sharing. Add authenticated device ingress with isolated sessions before enabling remote telemetry. |

The current dashboard omits the private walk replay. The original local data and Git history require owner review before publication. The demo HTTP API only serves the dashboard and explicitly selected benchmark report. The native engine and local edge transports are the inference entry points.
