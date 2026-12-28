package org.navresilient.app;

import java.io.BufferedOutputStream;
import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.OutputStream;
import java.nio.charset.StandardCharsets;
import java.util.concurrent.ArrayBlockingQueue;
import java.util.concurrent.TimeUnit;
import java.util.function.Consumer;

/** One private, bounded capture. Disk backpressure ends recording without blocking navigation. */
final class FieldRecorder {
    private static final int LIMIT = 8 * 1024 * 1024;
    private static boolean writing;
    private final ArrayBlockingQueue<String> queue = new ArrayBlockingQueue<>(256);
    private volatile String end;
    private final long origin;

    static synchronized boolean isWriting() { return writing; }

    static synchronized FieldRecorder start(File file, long origin, Consumer<String> complete) throws IOException {
        if (writing || !file.createNewFile()) throw new IOException("A capture already exists");
        writing = true;
        return new FieldRecorder(file, origin, complete);
    }

    private FieldRecorder(File file, long origin, Consumer<String> complete) {
        this.origin = origin;
        new Thread(() -> write(file, complete), "field-recorder").start();
    }

    void event(long now, String type, String fields) {
        if (end == null && !queue.offer("{\"type\":\"" + type + "\",\"elapsed_ms\":"
                + millis(now) + fields + "}\n")) finish("queue_limit");
    }

    synchronized void finish(String reason) {
        if (end == null) end = reason;
    }

    long millis(long stamp) { return (stamp - origin) / 1_000_000L; }

    static String number(double value) { return Double.isFinite(value) ? Double.toString(value) : "null"; }

    static String vector(float[] value) {
        return value == null ? "null" : "[" + number(value[0]) + "," + number(value[1]) + "," + number(value[2]) + "]";
    }

    private void write(File file, Consumer<String> complete) {
        String result = "Recording ready to export.";
        try (OutputStream out = new BufferedOutputStream(new FileOutputStream(file))) {
            int size = writeLine(out, "{\"type\":\"header\",\"schema\":\"navresilient-field-v1\",\"target_hz\":10}\n");
            long lastFlush = System.nanoTime();
            while (end == null || !queue.isEmpty()) {
                String line = queue.poll(100, TimeUnit.MILLISECONDS);
                if (line != null) {
                    if (size + line.length() + 128 > LIMIT) {
                        end = "file_limit";
                        break;
                    }
                    size += writeLine(out, line);
                }
                long now = System.nanoTime();
                if (now - lastFlush > 1_000_000_000L) {
                    out.flush();
                    lastFlush = now;
                }
            }
            writeLine(out, "{\"type\":\"end\",\"reason\":\"" + end + "\"}\n");
            if (!"stopped".equals(end)) result = "Recording reached its limit. Export the partial capture.";
        } catch (IOException | InterruptedException e) {
            finish("write_failed");
            result = "Recording could not finish. A partial capture may be available.";
        } finally {
            queue.clear();
            synchronized (FieldRecorder.class) { writing = false; }
            complete.accept(result);
        }
    }

    private static int writeLine(OutputStream out, String value) throws IOException {
        byte[] bytes = value.getBytes(StandardCharsets.US_ASCII);
        out.write(bytes);
        return bytes.length;
    }
}
