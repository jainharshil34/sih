# SIH26168 deliverables and acceptance

Two runnable deliverables are available. The [native Android app](../android/README.md) performs local IMU/GNSS estimation and uses offline road coverage. The Python edge distribution exposes the same sensor contract via standard I/O and isolated loopback transports, accepts external IMU observations, and can load an independent offline road map. See the [field-test handoff](FIELD_TEST.md) for the current APK, map preflight, and bench results.

## Edge deployment

Build an installable wheel from the repository root and keep the two deployable assets alongside it.

```powershell
./.venv-sih/Scripts/python.exe -m pip wheel --no-deps --no-build-isolation . --wheel-dir build/edge/dist
python -m pip install ./build/edge/dist/navresilient-1.0.0-py3-none-any.whl
navresilient-edge --mode stdio --fs 200 --velocity-model artifacts/models/tcn_velocity.safetensors --map artifacts/maps/worcestershire.graphml.gz --ref-lat 52.23328 --ref-lon -2.138977
```

Feed newline-delimited sensor frames from the FOG adapter. Timestamp all measurements with one monotonic clock in seconds and convert to the [SI-unit input contract](INTEGRATION.md). Choose the map and reference origin for the operating region. The nominal rate is the IMU rate. The edge navigation state is emitted per valid IMU frame and the trained TCN runs at its lower training cadence. An explicit GNSS loss event starts inertial propagation immediately. With no such event, the engine uses the configured time since the last accepted fix.

The [paced CLI harness](../scripts/check_edge_delivery.py) times real subprocess input, output and JSON serialization. Use `--input` with a real JSONL capture to replay its original timestamps, and `--require-deadlines` to fail the check on late positions. Software replay tests are useful for integration; the hardware acceptance run must measure acquisition-to-output latency and resource use on the actual FOG and edge host.

## Accuracy evidence

The independent OpenStreetMap extracts and paired vehicle GNSS support traceable replay scoring. The tested estimator sees phone IMU throughout and paired GNSS only outside each scheduled outage. Endpoint drift is percentage of reference distance during the outage. S-Vw12 is a known regression route. S-Vw6 and S-Vw8 were excluded from training and from tuning the evaluated configurations.

| Case | Distance | Edge with AI speed and map | Android core with model and map |
|---|---:|---:|---:|
| S-Vw12, 40 s regression | 1,013.98 m | 1.29% (13.11 m) | 2.79% (28.28 m) |
| S-Vw12, 15 s regression | 399.95 m | 6.53% (26.12 m) | 9.45% (37.79 m) |
| S-Vw6, 6.1 s holdout | 50.67 m | 7.98% (4.05 m) | 33.84% (17.15 m) |
| S-Vw8, 11.4 s holdout | 50.13 m | 14.25% (7.15 m) | 16.37% (8.21 m) |
| S-Vw6, 103 s holdout | 920.49 m | 42.15% (387.97 m) | 42.83% (394.26 m) |
| S-Vw8, 127 s holdout | 859.44 m | 30.62% (263.14 m) | 30.74% (264.23 m) |

The [replay reports](../figures/deliverables/) contain absolute error, speed and heading diagnostics and individual outcomes. Android accuracy measurements are from its Java core running on a desktop JVM. The signed APK was also installed on an API 35 emulator, where simulated fixes exercised GNSS aiding, timeout-based dead reckoning and recovery. The inertial screen rendered the bundled offline roads and reported 10.0 Hz in that smoke test. The phone receiver, platform scheduling, gravity/gyro availability and lower-end performance require a physical-device run. Alternative tiers with experimental residual correction remain separately identified in the suite.

The [long-run position plot](../figures/deliverables/paired/position_plot_S-Vw12.png) compares the edge tiers with paired GNSS. The [sparse phone GNSS replay](../figures/deliverables/phone-fixes/metrics_S-Vw12.json) reached 50.17% even with AI and map matching, and was already inertial before the scheduled outage. The [paced 200 Hz host run](../figures/deliverables/edge-200hz.json) produced 4,000 positions from 4,000 inputs with offline mapping configured, and 127 exceeded the 5 ms host deadline. These runs describe bench behavior and do not substitute for physical phone or FOG acceptance.

## Acceptance still open

- **Accuracy across routes and mounts.** The 50 m trials failed on at least one route on both implementations. The longer urban holdouts also exceeded the target. Freeze the measured cases as regressions. Investigate heading and road selection on short turns, stop/start behavior during longer outages, and the phone model's low-speed bias. Validate a revised candidate on additional unseen routes. Use survey-grade or otherwise suitable reference data before claiming lane-level accuracy.
- **Working device demo.** On representative Android 7+ phones, verify permission handling, offline map import, continuous marker movement through loss/recovery, and sustained 10 Hz acquisition-to-position output. Test mount angle changes, vehicle vibration, stops, turns, and behavior without a magnetometer.
- **External FOG deployment.** Run the local interface against the intended FOG and target edge hardware at roughly 200 Hz. Record deadline misses, dropped frames, GNSS handoff and long-run resource use with mapping enabled.
- **Field location data.** Share only authorized test traces. Keep raw telemetry loopback-bound until an authenticated remote transport is required and verified.

The [engineering roadmap](SIH_ROADMAP.md) describes the wider validation and release sequence. Current replay evidence applies to its identified recordings, maps and configurations.
