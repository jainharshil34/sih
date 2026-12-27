package org.navresilient.app;

import java.io.File;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.util.List;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;

/** Host checks for the bounded recorder and sensor timestamp acceptance. */
public final class FieldCheck {
    public static void main(String[] args) throws Exception {
        if (SensorSession.fresh(1000, 0, 100) || SensorSession.fresh(1000, 1001, 100)
            || SensorSession.fresh(1000, 900, 100) || !SensorSession.fresh(1000, 901, 100)) {
            throw new AssertionError("Invalid sensor freshness boundary");
        }
        File directory = Files.createTempDirectory("navresilient-field-check").toFile();
        File file = new File(directory, "field.jsonl");
        try {
            CountDownLatch done = new CountDownLatch(1);
            FieldRecorder recorder = FieldRecorder.start(file, 200_000_000L, message -> done.countDown());
            recorder.event(300_000_000L, "step", ",\"lat\":" + FieldRecorder.number(Double.NaN));
            recorder.finish("stopped");
            if (!done.await(5, TimeUnit.SECONDS) || FieldRecorder.isWriting())
                throw new AssertionError("Capture did not finalize");
            List<String> lines = Files.readAllLines(file.toPath(), StandardCharsets.US_ASCII);
            if (lines.size() != 3 || !lines.get(0).contains("navresilient-field-v1")
                || !lines.get(1).contains("\"elapsed_ms\":100,\"lat\":null")
                || !lines.get(2).contains("\"reason\":\"stopped\"")) {
                throw new AssertionError("Unexpected capture JSONL");
            }
            try {
                FieldRecorder.start(file, 200_000_000L, message -> {});
                throw new AssertionError("Existing capture could be overwritten");
            } catch (IOException expected) {
                if (!Files.readAllLines(file.toPath()).equals(lines)) throw expected;
            }
            if (!file.delete()) throw new IOException("Cannot reset test capture");
            CountDownLatch capped = new CountDownLatch(1);
            FieldRecorder limited = FieldRecorder.start(file, 0, message -> capped.countDown());
            limited.event(1, "step", ",\"payload\":\"" + new String(new char[8 * 1024 * 1024]).replace('\0', 'x') + "\"");
            if (!capped.await(5, TimeUnit.SECONDS) || file.length() >= 8 * 1024 * 1024
                || !Files.readAllLines(file.toPath()).get(1).contains("file_limit")) {
                throw new AssertionError("Recorder failed to cap the file");
            }
        } finally {
            Files.deleteIfExists(file.toPath());
            Files.deleteIfExists(directory.toPath());
        }
        System.out.println("Field checks passed: stale/future timestamps, finalization, no overwrite, byte cap");
    }
}
