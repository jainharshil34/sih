# NavResilient for Android

The native app runs the trained velocity model and its position estimator on the phone. It uses Android's accelerometer, gyroscope and GPS provider, and uses gravity and magnetic field sensors when available. It requests precise location in the foreground. The APK contains no Internet permission, cloud SDK, account requirement, or dependency on the Python edge server.

## Install and use

Install the signed native field-test APK on Android 7.0 or newer. A phone needs a functioning accelerometer, gyroscope and GNSS receiver. The APK uses the platform sensor and location APIs and bundles ARM64, ARMv7, x86-64 and x86 libraries. [Shared engine and SDK](../docs/NATIVE_ENGINE.md)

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

Install a full JDK, Android NDK r27 or later, and Android SDK packages `platforms;android-35` and `build-tools;35.0.0`. Start from the repository root after installing the Python dependencies. [Android NDK downloads](https://developer.android.com/ndk/downloads)

```powershell
./scripts/build-android.ps1 -Sdk 'C:/path/to/Android/Sdk' -OutputName NavResilient-native-field-test.apk
adb install -r build/android/NavResilient-native-field-test.apk
```

The build exports the model, compiles the shared C++ library, packages the road snapshot, and signs a local debug APK. Pass `-MotionHeads build/native/motion_heads.safetensors` to bundle the trained acceleration head. The generated APK targets API 35 and supports API 24+. The signing key is for testing.

## Verification

```powershell
./.venv-sih/Scripts/python.exe -B -m scripts.check_android_core
./.venv-sih/Scripts/python.exe -B -m scripts.benchmark_android --duration 40
```

These commands check the Java comparison implementation. Use the [native replay and latency commands](../docs/NATIVE_ENGINE.md#replay-and-latency) for the shared C++ engine. Hardware acceptance requires a mounted phone run with recorded sensor timestamps, an independent position reference, measured update rate, offline map coverage, and an observed blackout and recovery. [Deliverables evidence](../docs/SIH_DELIVERABLES.md)
