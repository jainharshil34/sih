package org.navresilient.core;

import java.io.BufferedInputStream;
import java.io.DataInputStream;
import java.io.IOException;
import java.io.InputStream;

/** Fixed-shape CPU inference for the exported NavResilient TCN. */
public final class VelocityModel {
    public static final int WINDOW = 20;
    private static final int WIDTH = 32;
    private final Block[] blocks = new Block[3];
    private final Head velocity, variance;
    private final float[][] workA = new float[WIDTH][WINDOW];
    private final float[][] workB = new float[WIDTH][WINDOW];
    private final float[][] workC = new float[WIDTH][WINDOW];
    private final float[] pooled = new float[WIDTH];

    public VelocityModel(InputStream source) throws IOException {
        try (DataInputStream in = new DataInputStream(new BufferedInputStream(source))) {
            if (in.readInt() != 0x4e565431) throw new IOException("Unsupported velocity model format");
            for (int i = 0; i < 3; i++) blocks[i] = new Block(in, i == 0 ? 6 : WIDTH, 1 << i);
            velocity = new Head(in);
            variance = new Head(in);
            if (in.read() != -1) throw new IOException("Unexpected model data");
        }
    }

    private static float[] read(DataInputStream in, int count) throws IOException {
        float[] values = new float[count];
        for (int i = 0; i < count; i++) {
            values[i] = in.readFloat();
            if (!Float.isFinite(values[i])) throw new IOException("Invalid model coefficient");
        }
        return values;
    }

    private static final class Conv {
        final float[] weights, bias;
        final int inputWidth, kernel, dilation;

        Conv(DataInputStream in, int inputWidth, int kernel, int dilation, boolean normalize) throws IOException {
            this.inputWidth = inputWidth;
            this.kernel = kernel;
            this.dilation = dilation;
            weights = read(in, WIDTH * inputWidth * kernel);
            bias = read(in, WIDTH);
            if (!normalize) return;
            float[] scale = read(in, WIDTH), shift = read(in, WIDTH);
            float[] mean = read(in, WIDTH), var = read(in, WIDTH);
            int stride = inputWidth * kernel;
            for (int o = 0; o < WIDTH; o++) {
                if (var[o] < 0) throw new IOException("Invalid batch-normalization variance");
                float gain = (float) (scale[o] / Math.sqrt(var[o] + 1e-5));
                bias[o] = (bias[o] - mean[o]) * gain + shift[o];
                for (int k = o * stride; k < (o + 1) * stride; k++) weights[k] *= gain;
            }
        }

        void apply(float[][] input, float[][] output, boolean relu) {
            for (int o = 0; o < WIDTH; o++) {
                int start = o * inputWidth * kernel;
                for (int t = 0; t < WINDOW; t++) {
                    float value = bias[o];
                    for (int c = 0; c < inputWidth; c++) {
                        int offset = start + c * kernel;
                        for (int k = 0; k < kernel; k++) {
                            int j = t + (k - kernel / 2) * dilation;
                            if (j >= 0 && j < WINDOW) value += weights[offset + k] * input[c][j];
                        }
                    }
                    output[o][t] = relu ? Math.max(0f, value) : value;
                }
            }
        }
    }

    private static final class Block {
        final Conv first, second, projection;
        Block(DataInputStream in, int inputs, int dilation) throws IOException {
            first = new Conv(in, inputs, 3, dilation, true);
            second = new Conv(in, WIDTH, 3, dilation, true);
            projection = inputs == WIDTH ? null : new Conv(in, inputs, 1, 1, false);
        }
    }

    private static final class Head {
        final float[] first, bias, last;
        final float outputBias;
        Head(DataInputStream in) throws IOException {
            first = read(in, WIDTH * 16);
            bias = read(in, 16);
            last = read(in, 16);
            outputBias = read(in, 1)[0];
        }
        double apply(float[] input) {
            float value = outputBias;
            for (int i = 0; i < bias.length; i++) {
                float h = bias[i];
                for (int j = 0; j < WIDTH; j++) h += first[i * WIDTH + j] * input[j];
                value += Math.max(0f, h) * last[i];
            }
            return value;
        }
    }

    /** Returns forward speed and log variance. Input is channel-major, oldest sample first. */
    public synchronized double[] predict(float[][] window) {
        if (window.length != 6) throw new IllegalArgumentException("Expected six IMU channels");
        for (float[] channel : window) if (channel.length != WINDOW)
            throw new IllegalArgumentException("Expected twenty frames");
        float[][] input = window;
        for (int i = 0; i < blocks.length; i++) {
            Block b = blocks[i];
            b.first.apply(input, workA, true);
            float[][] output = input == workB ? workC : workB;
            b.second.apply(workA, output, true);
            if (b.projection != null) {
                b.projection.apply(input, workA, false);
                input = workA;
            }
            for (int c = 0; c < WIDTH; c++)
                for (int t = 0; t < WINDOW; t++) output[c][t] += input[c][t];
            input = output;
        }
        for (int c = 0; c < WIDTH; c++) {
            float sum = 0;
            for (float value : input[c]) sum += value;
            pooled[c] = sum / WINDOW;
        }
        double raw = velocity.apply(pooled);
        double speed = Math.max(raw, 0) + Math.log1p(Math.exp(-Math.abs(raw)));
        return new double[] {speed, Math.max(-4.6, Math.min(3.2, variance.apply(pooled)))};
    }
}
