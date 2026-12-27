package org.navresilient.app;

import android.annotation.SuppressLint;
import android.content.Context;
import android.hardware.Sensor;
import android.hardware.SensorEvent;
import android.hardware.SensorEventListener;
import android.hardware.SensorManager;
import android.location.GnssStatus;
import android.location.Location;
import android.location.LocationListener;
import android.location.LocationManager;
import android.os.Bundle;
import android.os.Handler;
import android.os.HandlerThread;
import android.os.SystemClock;
import static org.navresilient.app.FieldRecorder.number;
import static org.navresilient.app.FieldRecorder.vector;
import org.navresilient.core.Navigator;

/** All measurements and ticks are serialized on a single worker using elapsed realtime. */
final class SensorSession implements SensorEventListener, LocationListener, AutoCloseable {
    interface Output {
        void state(Navigator.State state);
        void status(String description);
        void sensorGap();
    }

    private final java.util.function.Supplier<Navigator> factory;
    private Navigator navigator;
    private final FieldRecorder recorder;
    private final Output output;
    private final SensorManager sensors;
    private final LocationManager locations;
    private final HandlerThread thread = new HandlerThread("navigation");
    private final Handler worker;
    private final float[] acc = new float[3], gyro = new float[3], gravity = new float[3], mag = new float[3];
    private final float[] accSum = new float[3], gyroSum = new float[3];
    private int accCount, gyroCount;
    private boolean shock;
    private long accTime, gyroTime, gravityTime, magTime;
    private volatile boolean closed;
    private boolean reportedUnavailable;
    private long startedAt, firstUsableSample, lastStep;
    private long nextTick;
    private final GnssStatus.Callback receiver = new GnssStatus.Callback() {
        @Override public void onStopped() {
            signalLost();
            output.status("GNSS receiver stopped. Tracking continues from the last accepted fix.");
        }
    };

    SensorSession(Context context, java.util.function.Supplier<Navigator> factory, FieldRecorder recorder, Output output) {
        this.factory = factory;
        this.navigator = factory.get();
        this.recorder = recorder;
        this.output = output;
        sensors = (SensorManager) context.getSystemService(Context.SENSOR_SERVICE);
        locations = (LocationManager) context.getSystemService(Context.LOCATION_SERVICE);
        thread.start();
        worker = new Handler(thread.getLooper());
        worker.post(this::startWorker);
    }

    private boolean register(int type, int intervalMicros) {
        Sensor sensor = sensors.getDefaultSensor(type);
        return sensor != null && sensors.registerListener(this, sensor, intervalMicros, 0, worker);
    }

    @SuppressLint("MissingPermission")
    private void startWorker() {
        if (!register(Sensor.TYPE_ACCELEROMETER, 20000) || !register(Sensor.TYPE_GYROSCOPE, 20000)) {
            output.status("This phone needs both an accelerometer and a gyroscope for inertial tracking.");
            close();
            return;
        }
        register(Sensor.TYPE_GRAVITY, 50000);
        register(Sensor.TYPE_MAGNETIC_FIELD, 50000);
        try {
            if (locations.getProvider(LocationManager.GPS_PROVIDER) == null) {
                output.status("This phone has no GPS provider.");
                close();
                return;
            }
            locations.registerGnssStatusCallback(receiver, worker);
            locations.requestLocationUpdates(LocationManager.GPS_PROVIDER, 0, 0, this, worker.getLooper());
            output.status(locations.isProviderEnabled(LocationManager.GPS_PROVIDER)
                ? "Waiting for a precise GNSS fix. Keep the phone mounted with a clear view of the sky."
                : "Turn on Location to obtain the first GNSS fix.");
            nextTick = SystemClock.uptimeMillis();
            startedAt = firstUsableSample = SystemClock.elapsedRealtimeNanos();
            worker.post(tick);
        } catch (SecurityException | IllegalArgumentException e) {
            output.status("GNSS could not start. Check precise location permission and Location settings.");
            close();
        }
    }

    private final Runnable tick = new Runnable() {
        @Override public void run() {
            if (closed) return;
            long now = SystemClock.elapsedRealtimeNanos();
            if (lastStep > 0 && now - lastStep >= 300_000_000L) resetAfterGap(now);
            boolean fresh = fresh(now, accTime, 300_000_000L) && fresh(now, gyroTime, 300_000_000L);
            if (fresh) {
                if (reportedUnavailable) {
                    output.status("Motion sensors resumed. Waiting for a fresh GNSS fix.");
                    record(now, "imu_resumed", "");
                }
                reportedUnavailable = false;
                average(acc, accSum, accCount);
                average(gyro, gyroSum, gyroCount);
                accCount = 0; gyroCount = 0;
                float[] g = fresh(now, gravityTime, 500_000_000L) ? gravity : null;
                float[] m = fresh(now, magTime, 500_000_000L) ? mag : null;
                Navigator.State state = navigator.step(now / 1e9, acc, gyro, g, m, shock);
                if (recorder != null) record(now, "step", ",\"acc_mps2\":" + vector(acc)
                    + ",\"gyro_radps\":" + vector(gyro) + ",\"gravity_mps2\":" + vector(g)
                    + ",\"mag_ut\":" + vector(m) + ",\"shock\":" + shock
                    + ",\"mode\":\"" + state.mode + "\",\"lat\":" + number(state.latitude)
                    + ",\"lon\":" + number(state.longitude) + ",\"speed_mps\":" + number(state.speed)
                    + ",\"heading_rad\":" + number(state.heading) + ",\"uncertainty_m\":" + number(state.uncertainty)
                    + ",\"aligned\":" + state.calibrated + ",\"model_used\":" + state.modelUsed
                    + ",\"road_matched\":" + state.roadMatched);
                output.state(state);
                lastStep = now;
                shock = false;
            } else if (!reportedUnavailable && now - startedAt >= 300_000_000L) {
                resetAfterGap(now);
            }
            nextTick += 100;
            if (nextTick <= SystemClock.uptimeMillis()) nextTick = SystemClock.uptimeMillis() + 100;
            worker.postAtTime(this, nextTick);
        }
    };

    private void resetAfterGap(long now) {
        navigator = factory.get();
        firstUsableSample = now;
        lastStep = 0;
        accTime = gyroTime = gravityTime = magTime = 0;
        java.util.Arrays.fill(accSum, 0);
        java.util.Arrays.fill(gyroSum, 0);
        accCount = gyroCount = 0;
        shock = false;
        reportedUnavailable = true;
        record(now, "imu_gap", "");
        output.sensorGap();
    }

    static boolean fresh(long now, long sample, long limit) {
        return sample > 0 && now >= sample && now - sample < limit;
    }

    @Override public void onSensorChanged(SensorEvent event) {
        if (closed || event.timestamp < firstUsableSample
            || !fresh(SystemClock.elapsedRealtimeNanos(), event.timestamp, 500_000_000L)
            || event.values.length < 3 || !Float.isFinite(event.values[0])
            || !Float.isFinite(event.values[1]) || !Float.isFinite(event.values[2])) return;
        float[] target;
        switch (event.sensor.getType()) {
            case Sensor.TYPE_ACCELEROMETER:
                accumulate(accSum, event.values);
                accCount++;
                float[] v = event.values;
                float magnitudeSquared = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
                shock |= magnitudeSquared > 23 * 23 || magnitudeSquared < 9;
                accTime = event.timestamp;
                return;
            case Sensor.TYPE_GYROSCOPE:
                accumulate(gyroSum, event.values);
                gyroCount++;
                gyroTime = event.timestamp;
                return;
            case Sensor.TYPE_GRAVITY: target = gravity; gravityTime = event.timestamp; break;
            case Sensor.TYPE_MAGNETIC_FIELD:
                if (event.accuracy == SensorManager.SENSOR_STATUS_UNRELIABLE) { magTime = 0; return; }
                target = mag; magTime = event.timestamp; break;
            default: return;
        }
        System.arraycopy(event.values, 0, target, 0, 3);
    }

    private static void accumulate(float[] sum, float[] value) {
        for (int i = 0; i < sum.length; i++) sum[i] += value[i];
    }

    private static void average(float[] output, float[] sum, int count) {
        if (count == 0) return;
        for (int i = 0; i < output.length; i++) {
            output[i] = sum[i] / count;
            sum[i] = 0;
        }
    }

    @Override public void onAccuracyChanged(Sensor sensor, int accuracy) {}

    @Override public void onLocationChanged(Location location) {
        if (closed) return;
        long now = SystemClock.elapsedRealtimeNanos();
        long stamp = location.getElapsedRealtimeNanos();
        double speed = location.hasSpeed() ? location.getSpeed() : Double.NaN;
        double bearing = location.hasBearing() ? Math.toRadians(location.getBearing()) : Double.NaN;
        double accuracy = location.hasAccuracy() ? location.getAccuracy() : Double.NaN;
        boolean eligible = !reportedUnavailable && stamp >= firstUsableSample
            && fresh(now, stamp, 1_250_000_000L) && location.hasAccuracy();
        boolean accepted = eligible && navigator.fix(stamp / 1e9, location.getLatitude(), location.getLongitude(),
            speed, bearing, accuracy);
        if (recorder != null) record(now, "gnss", ",\"fix_elapsed_ms\":" + recorder.millis(stamp)
            + ",\"lat\":" + number(location.getLatitude()) + ",\"lon\":" + number(location.getLongitude())
            + ",\"speed_mps\":" + number(speed) + ",\"heading_rad\":" + number(bearing)
            + ",\"accuracy_m\":" + number(accuracy) + ",\"eligible\":" + eligible + ",\"accepted\":" + accepted);
    }

    private void record(long now, String type, String fields) {
        if (recorder != null) recorder.event(now, type, fields);
    }

    private void signalLost() {
        if (closed) return;
        navigator.signalLost();
        record(SystemClock.elapsedRealtimeNanos(), "gnss_lost", "");
    }

    @Override public void onProviderDisabled(String provider) { signalLost(); }
    @Override public void onProviderEnabled(String provider) {}
    @Override public void onStatusChanged(String provider, int status, Bundle extras) {}

    @Override public void close() {
        if (closed) return;
        closed = true;
        worker.removeCallbacks(tick);
        worker.post(() -> {
            try {
                sensors.unregisterListener(this);
                locations.removeUpdates(this);
                locations.unregisterGnssStatusCallback(receiver);
            } finally {
                if (recorder != null) recorder.finish("stopped");
                thread.quitSafely();
            }
        });
    }
}
