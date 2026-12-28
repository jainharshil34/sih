package org.navresilient.core;

/** Owner of one native estimator. The Android sensor worker serializes all calls. */
public final class NativeNavigator implements AutoCloseable {
    static { System.loadLibrary("navresilient_core"); }

    private static final Navigator.Mode[] MODES = {Navigator.Mode.WAITING_FOR_GNSS, Navigator.Mode.GNSS_AIDED,
        Navigator.Mode.DEAD_RECKONING, Navigator.Mode.RECOVERING};
    private final double[] state = new double[11];
    private long handle;

    public NativeNavigator(byte[] model, byte[] roads) {
        handle = create(model, roads);
        if (handle == 0) throw new IllegalArgumentException("Invalid native model or offline road map");
    }

    public boolean push(double time, float[] accel, float[] gyro, float[] gravity, float[] magnetometer) {
        return propagate(handle, time, accel, gyro, gravity, magnetometer, state);
    }

    public Navigator.State snapshot(boolean shock) {
        return new Navigator.State(MODES[(int) state[6]], state[0], state[1], state[2], state[3], state[4],
            state[5], state[8] != 0, state[9] != 0, state[7] != 0, shock || state[10] != 0);
    }

    public boolean fix(double time, double lat, double lon, double alt, double speed, double course, double accuracy) {
        return applyFix(handle, time, lat, lon, alt, speed, course, accuracy);
    }

    public void signalLost() { lost(handle); }

    @Override public void close() {
        destroy(handle);
        handle = 0;
    }

    private static native long create(byte[] model, byte[] roads);
    private static native void destroy(long handle);
    private static native void lost(long handle);
    private static native boolean applyFix(long handle, double time, double lat, double lon, double alt,
        double speed, double course, double accuracy);
    private static native boolean propagate(long handle, double time, float[] accel, float[] gyro,
        float[] gravity, float[] magnetic, double[] state);
}
