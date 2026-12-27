# NavResilient for Android

The native app runs the trained velocity model and its position estimator on the phone. It uses Android's accelerometer, gyroscope and GPS provider, and uses gravity and magnetic field sensors when available. It requests precise location in the foreground. The APK contains no Internet permission, cloud SDK, account requirement, or dependency on the Python edge server.

## Install and use

Install the signed debug APK on Android 7.0 or newer. A phone needs a functioning accelerometer, gyroscope and GNSS receiver to demonstrate inertial operation. The map, inference and view code use platform APIs and Java, with no native ABI or Google Play Services dependency.

1. Open the app and mount the phone while parked.
2. Select **Start tracking**, grant precise location and wait for a fix outdoors. Alignment learns from motion while GNSS is available.
3. During signal loss the app switches to **Inertial tracking** and continues to update position and uncertainty. Returning fixes move the output back toward GNSS.
4. Use **Stop tracking** when finished. Leaving the foreground stops the sensor session.

The bundled independent road snapshot covers the Worcestershire demo route. Outside that area the app can estimate position without map constraints. Prepare a local OSM or GraphML extract for the test site and import the generated snapshot with the system file picker:

```powershell
./.venv-sih/Scripts/python.exe -B -m scripts.prepare_android --map private/local-area.osm --map-only build/local-area.nvr.gz
```

The [field-test handoff](../docs/FIELD_TEST.md) covers route coverage checks, the opt-in diagnostic recording, and the manual test sequence.

## Build from source

Install a full JDK and Android SDK packages `platforms;android-35` and `build-tools;35.0.0`. Start from the repository root after installing the Python dependencies.

```powershell
./scripts/build-android.ps1 -Sdk 'C:/path/to/Android/Sdk' -OutputName NavResilient-field-test.apk
adb install -r build/android/NavResilient-field-test.apk
```

The build exports numeric tensors from the repository Safetensors checkpoint, folds inference-time batch normalization in the Java runtime, packages the road snapshot, and signs an installable local debug APK. The debug key remains in the ignored build directory. The generated APK targets API 35 and supports API 24+. The signing key is for testing.

## Verification

```powershell
./.venv-sih/Scripts/python.exe -B -m scripts.check_android_core
./.venv-sih/Scripts/python.exe -B -m scripts.benchmark_android --duration 40
```

The first command compares the exported Java TCN with Python and checks map loading and GNSS transitions. The second replays IO-VNBD through the actual Android estimator on a host JVM. Hardware acceptance requires a mounted phone run with recorded sensor timestamps, an independent position reference, measured update rate, offline map coverage, and an observed blackout and recovery. Use the accuracy and device gates in [the deliverables evidence](../docs/SIH_DELIVERABLES.md).
