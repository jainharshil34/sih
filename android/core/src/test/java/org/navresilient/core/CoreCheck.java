package org.navresilient.core;

import java.io.BufferedInputStream;
import java.io.DataInputStream;
import java.io.FileInputStream;
import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.DataOutputStream;
import java.io.IOException;
import java.util.zip.GZIPOutputStream;

/** Executable JVM smoke and parity checks without Android or JUnit. */
public final class CoreCheck {
    public static void main(String[] args) throws Exception {
        VelocityModel model = new VelocityModel(new FileInputStream(args[0]));
        RoadMap map = new RoadMap(new FileInputStream(args[1]));
        if (map.size() < 100) throw new AssertionError("Incomplete test road snapshot");
        ByteArrayOutputStream invalid = new ByteArrayOutputStream();
        try (DataOutputStream out = new DataOutputStream(new GZIPOutputStream(invalid))) {
            out.writeInt(0x4e565231);
            out.writeInt(1);
            for (int i = 0; i < 4; i++) out.writeInt(i);
            out.writeByte(2);
        }
        try {
            new RoadMap(new ByteArrayInputStream(invalid.toByteArray()));
            throw new AssertionError("Invalid flag accepted in imported road snapshot");
        } catch (IOException expected) {
            if (!expected.getMessage().contains("direction flags")) throw expected;
        }
        try (DataInputStream in = new DataInputStream(new BufferedInputStream(new FileInputStream(args[2])))) {
            for (int n = in.readInt(); n > 0; n--) {
                float[][] window = new float[6][20];
                for (float[] channel : window) for (int t = 0; t < channel.length; t++) channel[t] = in.readFloat();
                double[] result = model.predict(window);
                for (double value : result) if (Math.abs(value - in.readFloat()) > .00015)
                    throw new AssertionError("Android TCN differs from trained Python network");
            }
        }
        Navigator nav = new Navigator(model, null);
        float[] flat = {0, 0, 9.81f}, still = {0, 0, 0};
        if (nav.step(0, flat, still, flat, null).mode != Navigator.Mode.WAITING_FOR_GNSS)
            throw new AssertionError("Published position without a fix");
        if (!nav.fix(.1, 52, -2, 10, 0, 2)) throw new AssertionError("Initial fix rejected");
        Navigator.State start = nav.step(.1, flat, still, flat, null);
        nav.signalLost();
        Navigator.State denied = nav.step(.2, flat, still, flat, null);
        if (denied.mode != Navigator.Mode.DEAD_RECKONING || denied.latitude <= start.latitude)
            throw new AssertionError("Loss did not produce continuous dead reckoning");
        if (nav.fix(.3, 53, -2, 10, 0, 2)) throw new AssertionError("Accepted isolated distant fix");
        if (!nav.fix(.3, denied.latitude, denied.longitude, 10, 0, 2))
            throw new AssertionError("Rejected nearby fix");
        if (nav.step(.3, flat, still, flat, null).mode != Navigator.Mode.RECOVERING)
            throw new AssertionError("Recovery mode not reported");
        System.out.println("Android core: model parity, offline map load, initial fix, blackout and recovery passed");
    }
}
