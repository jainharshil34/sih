package org.navresilient.core;

import java.io.DataInputStream;
import java.io.FilterInputStream;
import java.io.IOException;
import java.io.InputStream;
import java.nio.ByteBuffer;
import java.util.zip.GZIPInputStream;

/** Offline road segments in WGS84. Distances and matching are in a local plane. */
public final class RoadMap {
    public static final double METRES_PER_DEGREE = Math.PI * 6378137 / 180;
    public static final class Segment {
        public final double lat1, lon1, lat2, lon2;
        final boolean oneWay;

        Segment(double lat1, double lon1, double lat2, double lon2, boolean oneWay) {
            this.lat1 = lat1; this.lon1 = lon1; this.lat2 = lat2; this.lon2 = lon2;
            this.oneWay = oneWay;
        }
    }
    public static final class Match {
        final double east, north, bearing, distance;
        Match(double east, double north, double bearing, double distance) {
            this.east = east; this.north = north; this.bearing = bearing; this.distance = distance;
        }
    }

    private final Segment[] roads;

    public RoadMap(InputStream source) throws IOException {
        try (InputStream bounded = new FilterInputStream(source) {
            private int remaining = 2 * 1024 * 1024;

            @Override public int read() throws IOException {
                int value = in.read();
                if (value != -1 && --remaining < 0) throw new IOException("Compressed road snapshot is too large");
                return value;
            }

            @Override public int read(byte[] buffer, int offset, int length) throws IOException {
                int count = in.read(buffer, offset, Math.min(length, remaining + 1));
                if (count > 0 && (remaining -= count) < 0) throw new IOException("Compressed road snapshot is too large");
                return count;
            }

            @Override public long skip(long length) throws IOException {
                long count = in.skip(Math.min(length, remaining + 1));
                if (count > 0 && (remaining -= (int) count) < 0)
                    throw new IOException("Compressed road snapshot is too large");
                return count;
            }

            @Override public int available() throws IOException { return Math.min(remaining + 1, in.available()); }
        }; DataInputStream in = new DataInputStream(new GZIPInputStream(bounded))) {
            if (in.readInt() != 0x4e565231) throw new IOException("Unsupported road snapshot");
            int count = in.readInt();
            if (count < 1 || count > 60000) throw new IOException("Road snapshot size is out of range");
            roads = new Segment[count];
            for (int i = 0; i < count; i++) {
                double a = in.readInt() / 1e7, b = in.readInt() / 1e7;
                double c = in.readInt() / 1e7, d = in.readInt() / 1e7;
                if (Math.abs(a) >= 90 || Math.abs(c) >= 90 || Math.abs(b) > 180 || Math.abs(d) > 180)
                    throw new IOException("Road snapshot contains invalid coordinates");
                int direction = in.readUnsignedByte();
                if (direction > 1) throw new IOException("Road snapshot contains invalid direction flags");
                roads[i] = new Segment(a, b, c, d, direction == 1);
            }
            if (in.read() != -1) throw new IOException("Unexpected road snapshot data");
        }
    }

    public int size() { return roads.length; }
    public Segment segment(int i) { return roads[i]; }

    public byte[] nativeSnapshot() {
        ByteBuffer buffer = ByteBuffer.allocate(8 + 17 * roads.length);
        buffer.putInt(0x4e565231).putInt(roads.length);
        for (Segment road : roads) {
            buffer.putInt((int) Math.round(road.lat1 * 1e7)).putInt((int) Math.round(road.lon1 * 1e7));
            buffer.putInt((int) Math.round(road.lat2 * 1e7)).putInt((int) Math.round(road.lon2 * 1e7));
            buffer.put((byte) (road.oneWay ? 1 : 0));
        }
        return buffer.array();
    }

    Match match(double lat, double lon, double eastScale, double northScale, double heading, double speed) {
        Match best = null;
        double bestScore = Double.POSITIVE_INFINITY;
        for (Segment road : roads) {
            if (lat + 35 / northScale < Math.min(road.lat1, road.lat2) ||
                lat - 35 / northScale > Math.max(road.lat1, road.lat2) ||
                lon + 35 / eastScale < Math.min(road.lon1, road.lon2) ||
                lon - 35 / eastScale > Math.max(road.lon1, road.lon2)) continue;
            double ax = (road.lon1 - lon) * eastScale, ay = (road.lat1 - lat) * northScale;
            double dx = (road.lon2 - road.lon1) * eastScale, dy = (road.lat2 - road.lat1) * northScale;
            double length = dx * dx + dy * dy;
            if (length < .01) continue;
            double fraction = Navigator.clamp(-(ax * dx + ay * dy) / length, 0, 1);
            double ex = ax + dx * fraction, ny = ay + dy * fraction;
            double distance = Math.hypot(ex, ny);
            if (distance > 25) continue;
            double bearing = Math.atan2(dx, dy);
            double error = Math.abs(Navigator.wrap(bearing - heading));
            if (!road.oneWay && error > Math.PI / 2) {
                bearing = Navigator.wrap(bearing + Math.PI);
                error = Math.PI - error;
            }
            if (speed > 2 && error > Math.toRadians(55)) continue;
            double score = distance + 15 * error;
            if (score < bestScore) {
                bestScore = score;
                best = new Match(ex, ny, bearing, distance);
            }
        }
        return best;
    }
}
