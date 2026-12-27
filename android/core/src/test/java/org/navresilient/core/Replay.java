package org.navresilient.core;

import java.io.BufferedInputStream;
import java.io.DataInputStream;
import java.io.FileInputStream;
import java.util.Locale;

/** Drive the Android estimator with recorded phone IMU in the original sample order. */
public final class Replay {
    public static void main(String[] args) throws Exception {
        Navigator navigator = new Navigator(new VelocityModel(new FileInputStream(args[0])),
            new RoadMap(new FileInputStream(args[1])));
        try (DataInputStream in = new DataInputStream(new BufferedInputStream(new FileInputStream(args[2])))) {
            for (int n = in.readInt(); n > 0; n--) {
                double time = in.readDouble();
                float[] acc = vector(in), gyro = vector(in), gravity = vector(in), mag = vector(in);
                if (in.readBoolean()) {
                    navigator.fix(time, in.readDouble(), in.readDouble(), in.readDouble(), in.readDouble(), 2);
                }
                long start = System.nanoTime();
                Navigator.State state = navigator.step(time, acc, gyro, gravity, mag);
                long micros = (System.nanoTime() - start) / 1000;
                System.out.printf(Locale.ROOT, "%.6f,%.9f,%.9f,%s,%s,%s,%d,%.6f,%.6f%n", time, state.latitude,
                    state.longitude, state.mode, state.modelUsed, state.roadMatched, micros, state.speed, state.heading);
            }
        }
    }

    private static float[] vector(DataInputStream in) throws Exception {
        return new float[] {in.readFloat(), in.readFloat(), in.readFloat()};
    }
}
