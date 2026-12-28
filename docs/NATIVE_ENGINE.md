# Shared navigation engine

Android and the native edge SDK use the same C++ estimator. Android owns sensor delivery, offline rendering, and field recording. The edge library exposes a C interface for IMU and GNSS adapters. The existing Python estimator and Java core serve as replay and comparison implementations.

The core maintains 3D position, velocity, quaternion attitude, and accelerometer and gyroscope bias with a 15-state error covariance. GNSS, stationary detection, soft vehicle constraints, and learned forward speed update that state. Android requests nominally 50 Hz IMU delivery, propagates on synchronized gyro events, and publishes at 10 Hz. The edge propagates at the input cadence and uses separate MEMS and FOG noise settings.

NVT1 carries the original velocity and log-variance heads. NVT2 adds learned acceleration and can carry a stop classifier when the training data contains labeled stops. The packaged build uses the acceleration head to adjust uncertainty and combines it with transient acceleration during outages. Its stop detector uses inertial and speed cues. The supplied training drives contain zero sustained stop windows under the labeling rule. Vibration and mount disturbance checks use sensor cues and aided motion.

The map matcher queries a grid, retains up to eight candidates, and scores them using distance, heading, and segment endpoint continuity. A confident match contributes a soft cross-track observation. Existing NVR1 snapshots encode directed segments and remain importable. They have limited connectivity evidence for stacked roads, underpasses, and parking structures. Android caches local road geometry and interpolates marker movement independently of the estimate in the field log.

## Build and run

Use CMake with a C++17 compiler to build the standalone library. The [C interface](../native/include/navresilient.h) expects monotonic timestamps, acceleration including gravity in m/s², angular rates in rad/s, and one sensor thread per instance. The library runs independently of Python. The Python CLI adapts the existing JSON stream contract to the library.

```powershell
cmake -S native -B build/native/cmake
cmake --build build/native/cmake --config Release
ctest --test-dir build/native/cmake -C Release --output-on-failure

./.venv-sih/Scripts/python.exe -B -m scripts.train_native_motion
./.venv-sih/Scripts/python.exe -B -m scripts.prepare_android --out build/native --motion-heads build/native/motion_heads.safetensors
```

Place the built `navresilient_core.dll` or `libnavresilient_core.so` beside `velocity.bin` and optionally `roads.nvr.gz`. Use `--map site.nvr.gz` to select another snapshot, and `--sensor-profile fog` to use the FOG process noise settings. Sensor adapters supply the frame convention and units.

```powershell
./.venv-sih/Scripts/python.exe -B -m navresilient.cli --native-dir build/native --mode stdio --fs 200 --sensor-profile fog
./scripts/build-android.ps1 -OutputName NavResilient-native-field-test.apk -MotionHeads build/native/motion_heads.safetensors
```

Android requires NDK r27 or later. The APK bundles ARM64, ARMv7, x86-64, and x86 libraries and supports Android 7.0 onward. The original `NavResilient-field-test.apk` from PR #2 is the field-test comparison build.

## Replay and latency

```powershell
./.venv-sih/Scripts/python.exe -B -m scripts.benchmark_native --map build/native/roads.nvr.gz
./.venv-sih/Scripts/python.exe -B -m scripts.check_edge_delivery --native-dir build/native --seconds 60
```

The native replay uses paired vehicle GNSS as the position reference and an explicit scheduled loss event. The latency check uses a paced synthetic host stream. Physical Android and FOG measurements still determine hardware acceptance. Lane-level positioning on parallel roads and parking levels requires suitable map detail and independent position references. A fixed-lag smoother for delayed observations remains an optional extension.

| IO-VNBD replay | Distance | Endpoint error | Drift |
| --- | ---: | ---: | ---: |
| Vw12, 40 s regression | 1,013.98 m | 27.29 m | 2.69% |
| Vw6, 6.1 s | 50.67 m | 11.22 m | 22.14% |
| Vw6, 103 s | 920.49 m | 280.92 m | 30.52% |
| Vw8, 11.4 s | 50.13 m | 40.64 m | 81.08% |
| Vw8, 127 s | 859.44 m | 82.33 m | 9.58% |

Two of the five windows meet the SIH endpoint drift target. Vw12 was used during development to diagnose feedback between road matching and the velocity estimate. Vw8 was inspected during development to diagnose aided heading divergence on turns. The Vw8 short-window and Vw6 results keep urban accuracy open. The APK and native libraries are field-test candidates.

The API 35 emulator displayed 10.0 Hz and exercised GNSS aiding, loss, and reacquisition with injected fixes. The 60-second paced Windows host run emitted all 12,000 positions at 200 Hz. Schedule-to-position p99 was 0.94 ms, and 22 positions exceeded 5 ms. The Linux ARM64 library was cross-compiled and its ELF architecture was verified. Physical phone and external IMU performance remain open.

APK SHA-256 `b6f2ad255999bad6abe637a47892fabafed6eb08dd2758df968b2ce54763d9d3`
