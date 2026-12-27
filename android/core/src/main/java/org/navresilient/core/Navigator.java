package org.navresilient.core;

/** Local planar estimator. GNSS course is clockwise from true north. */
public final class Navigator {
    public enum Mode { WAITING_FOR_GNSS, GNSS_AIDED, DEAD_RECKONING, RECOVERING }

    public static final class State {
        public final Mode mode;
        public final double time, latitude, longitude, speed, heading, uncertainty;
        public final boolean modelUsed, roadMatched, calibrated, shock;
        State(Mode mode, double time, double latitude, double longitude, double speed, double heading,
              double uncertainty, boolean modelUsed, boolean roadMatched, boolean calibrated, boolean shock) {
            this.mode = mode; this.time = time; this.latitude = latitude; this.longitude = longitude; this.speed = speed;
            this.heading = heading; this.uncertainty = uncertainty; this.modelUsed = modelUsed;
            this.roadMatched = roadMatched; this.calibrated = calibrated; this.shock = shock;
        }
    }

    private final VelocityModel model;
    private final RoadMap map;
    private final float[][] window = new float[6][VelocityModel.WINDOW];
    private final double[] gravity = {0, 0, 0};
    private final double[] forward = {0, 1, 0};
    private double originLat, originLon, lonScale;
    private double east, north, velocity, heading, speedVariance = 4, positionVariance = 16;
    private double time = Double.NaN, lastFix = Double.NEGATIVE_INFINITY;
    private double previousSpeed, axIntegral, ayIntegral, azIntegral;
    private double dxOffset, dyOffset, yawBias, forwardEvidence;
    private double headingMagOffset = Double.NaN;
    private double recoveryTime, recoveryEast, recoveryNorth, recoverySpeed;
    private int frames, recoveryCount;
    private boolean fixed, denied, recovery, aligned, gravityReady;
    private double acceleration;
    private double velocityBias;
    private double biasFix = Double.NEGATIVE_INFINITY;
    private int biasLabels;

    public Navigator(VelocityModel model, RoadMap map) {
        this.model = model;
        this.map = map;
    }

    public boolean fix(double t, double lat, double lon, double speed, double course, double accuracy) {
        boolean speedKnown = Double.isFinite(speed) && speed >= 0 && speed <= 100;
        if (!Double.isFinite(t) || t <= lastFix || Math.abs(lat) >= 89.9 || Math.abs(lon) > 180 ||
            !Double.isFinite(lat) || !Double.isFinite(lon) || !(accuracy > 0 && accuracy <= 50)) return false;
        if (!fixed) {
            originLat = lat; originLon = lon;
            lonScale = RoadMap.METRES_PER_DEGREE * Math.cos(Math.toRadians(lat));
            positionVariance = accuracy * accuracy;
            velocity = speedKnown ? speed : 0;
            heading = Double.isFinite(course) ? wrap(course) : 0;
            fixed = true;
        } else {
            double e = (lon - originLon) * lonScale;
            double n = (lat - originLat) * RoadMap.METRES_PER_DEGREE;
            double error = Math.hypot(e - east, n - north);
            boolean far = error > Math.max(35, 4 * Math.sqrt(positionVariance + accuracy * accuracy));
            if (far) {
                if (!denied || accuracy > 20 || (recoveryCount > 0 && t <= recoveryTime)) return false;
                double gap = t - recoveryTime;
                double observed = Math.hypot(e - recoveryEast, n - recoveryNorth);
                double expected = (recoverySpeed + (speedKnown ? speed : velocity)) * gap * .5;
                recoveryCount = gap <= 3 && Math.abs(observed - expected) < 3 * accuracy ? recoveryCount + 1 : 1;
                recoveryTime = t; recoveryEast = e; recoveryNorth = n;
                recoverySpeed = speedKnown ? speed : velocity;
                if (recoveryCount < 3) return false;
            }
            double age = t - lastFix;
            if (!denied && speedKnown && age < 2.5 && Math.abs(speed - previousSpeed) > .7 && gravityReady)
                calibrateForward(Math.copySign(1, speed - previousSpeed));
            double gain = clamp(positionVariance / (positionVariance + accuracy * accuracy), .12, .9);
            double dx = (e - east) * gain, dy = (n - north) * gain;
            east += dx; north += dy;
            if (denied || recovery) { dxOffset -= dx; dyOffset -= dy; }
            positionVariance = Math.max(2, (1 - gain) * positionVariance);
            if (speedKnown) {
                velocity += .72 * (speed - velocity);
                speedVariance = 1;
            }
            if (Double.isFinite(course) && speedKnown && speed > 2.5)
                heading = wrap(heading + .65 * wrap(course - heading));
        }
        if (speedKnown) previousSpeed = speed;
        axIntegral = 0; ayIntegral = 0; azIntegral = 0;
        lastFix = t;
        recoveryCount = 0;
        recovery = recovery || denied;
        denied = false;
        return true;
    }

    public void signalLost() { if (fixed) denied = true; }

    public State step(double t, float[] acc, float[] gyro, float[] gravityHint, float[] mag) {
        return step(t, acc, gyro, gravityHint, mag, false);
    }

    public State step(double t, float[] acc, float[] gyro, float[] gravityHint, float[] mag, boolean transientShock) {
        if (!Double.isFinite(t) || (Double.isFinite(time) && t <= time))
            throw new IllegalArgumentException("IMU timestamps must increase");
        double dt = Double.isFinite(time) ? Math.min(t - time, .2) : .1;
        time = t;
        if (fixed && t - lastFix > 1.25) signalLost();
        double magnitude = norm(acc);
        boolean shock = transientShock || magnitude > 23 || magnitude < 3;
        updateGravity(acc, gravityHint, dt, shock);
        if (!gravityReady || !fixed)
            return new State(Mode.WAITING_FOR_GNSS, t, Double.NaN, Double.NaN, 0, 0, 0, false, false, aligned, shock);

        double gNorm = vectorNorm(gravity[0], gravity[1], gravity[2]);
        double gx = gravity[0] / gNorm, gy = gravity[1] / gNorm, gz = gravity[2] / gNorm;
        double dot = forward[0] * gx + forward[1] * gy + forward[2] * gz;
        double fx = forward[0] - dot * gx, fy = forward[1] - dot * gy, fz = forward[2] - dot * gz;
        double fNorm = vectorNorm(fx, fy, fz);
        if (fNorm < .05) {
            fx = Math.abs(gx) < .8 ? 1 : 0; fy = fx == 1 ? 0 : 1;
            dot = fx * gx + fy * gy;
            fx -= dot * gx; fy -= dot * gy; fz = -dot * gz;
            fNorm = vectorNorm(fx, fy, fz);
        }
        fx /= fNorm; fy /= fNorm; fz /= fNorm;
        double lx = gy * fz - gz * fy, ly = gz * fx - gx * fz, lz = gx * fy - gy * fx;
        double ax = acc[0] - gravity[0], ay = acc[1] - gravity[1], az = acc[2] - gravity[2];
        double linear = fx * ax + fy * ay + fz * az;
        double wUp = gyro[0] * gx + gyro[1] * gy + gyro[2] * gz;
        boolean stopped = !denied && previousSpeed < .45 && norm(gyro) < .06 && Math.abs(linear) < .35;
        if (stopped) yawBias += .02 * (wUp - yawBias);
        if (!shock && !denied && norm(gyro) < .16) {
            axIntegral += ax * dt; ayIntegral += ay * dt; azIntegral += az * dt;
        }
        acceleration += .2 * ((shock ? 0 : clamp(linear, -5, 4)) - acceleration);
        heading = wrap(heading - (wUp - yawBias) * dt);
        if (mag != null && norm(mag) > 20 && norm(mag) < 75 && !shock && aligned) {
            double magneticCourse = Math.atan2(mag[0] * lx + mag[1] * ly + mag[2] * lz,
                                               mag[0] * fx + mag[1] * fy + mag[2] * fz);
            if (!denied && velocity > 5 && Math.abs(wUp) < .12) {
                double offset = wrap(heading - magneticCourse);
                headingMagOffset = Double.isFinite(headingMagOffset)
                    ? wrap(headingMagOffset + .02 * wrap(offset - headingMagOffset)) : offset;
            } else if (denied && Double.isFinite(headingMagOffset)) {
                double correction = wrap(magneticCourse + headingMagOffset - heading);
                if (Math.abs(correction) < .45) heading = wrap(heading + .035 * correction);
            }
        }

        append(linear, lx * ax + ly * ay + lz * az, gx * ax + gy * ay + gz * az,
               fx * gyro[0] + fy * gyro[1] + fz * gyro[2], lx * gyro[0] + ly * gyro[1] + lz * gyro[2], wUp);
        speedVariance = Math.min(25, speedVariance + .5 * dt);
        velocity = stopped ? 0 : clamp(velocity + (aligned && !denied ? .35 * acceleration : 0) * dt, 0, 80);
        boolean modelUsed = false;
        boolean freshLabel = !denied && !recovery && lastFix != biasFix && t - lastFix <= .2
            && previousSpeed > 2.5 && Math.abs(acceleration) < .6 && Math.abs(wUp) < .12;
        if (model != null && (denied || freshLabel) && frames >= VelocityModel.WINDOW && !shock) {
            double[] estimate = model.predict(window);
            if (freshLabel) {
                velocityBias = .75 * velocityBias + .25 * clamp(previousSpeed - estimate[0], -8, 8);
                biasLabels++;
                biasFix = lastFix;
            }
            double predicted = estimate[0] + (biasLabels >= 3 ? velocityBias : 0);
            if (denied && Math.abs(predicted - velocity) < 7 && velocity > 1) {
                // Consecutive two-second TCN windows overlap heavily. Prevent
                // a burst of correlated observations from replacing the speed prior.
                double gain = Math.min(.018, speedVariance / (speedVariance + 6 + 4 * Math.exp(estimate[1])));
                velocity += gain * (predicted - velocity);
                speedVariance *= 1 - gain;
                modelUsed = true;
            }
        }
        east += velocity * Math.sin(heading) * dt;
        north += velocity * Math.cos(heading) * dt;
        if (denied) positionVariance = Math.min(1000000, positionVariance + (2 + speedVariance) * dt + velocity * dt);
        RoadMap.Match matched = map != null && denied && velocity > 1
            ? map.match(originLat + north / RoadMap.METRES_PER_DEGREE, originLon + east / lonScale,
                        lonScale, RoadMap.METRES_PER_DEGREE, heading, velocity)
            : null;
        if (matched != null) {
            double gain = .34 * (1 - matched.distance / 25);
            east += gain * matched.east; north += gain * matched.north;
            heading = wrap(heading + gain * .35 * wrap(matched.bearing - heading));
        }
        Mode mode = denied ? Mode.DEAD_RECKONING : recovery ? Mode.RECOVERING : Mode.GNSS_AIDED;
        double lat = originLat + (north + dyOffset) / RoadMap.METRES_PER_DEGREE;
        double lon = originLon + (east + dxOffset) / lonScale;
        double offset = Math.hypot(dxOffset, dyOffset);
        if (offset > .25) {
            double blend = Math.min(.6 * dt, 3 * dt / offset);
            dxOffset *= 1 - blend; dyOffset *= 1 - blend;
        } else { dxOffset = 0; dyOffset = 0; recovery = false; }
        return new State(mode, t, lat, lon, velocity, heading, Math.sqrt(positionVariance + offset * offset),
                         modelUsed, matched != null, aligned, shock);
    }

    private void updateGravity(float[] acc, float[] hint, double dt, boolean shock) {
        float[] source = hint != null && norm(hint) > 7 && norm(hint) < 12 ? hint : acc;
        double magnitude = norm(source);
        if (magnitude < 6 || magnitude > 13 || shock) return;
        if (gravityReady && source == hint) {
            double cosine = (gravity[0] * source[0] + gravity[1] * source[1] + gravity[2] * source[2]) /
                (magnitude * vectorNorm(gravity[0], gravity[1], gravity[2]));
            if (cosine < .86) {
                aligned = false;
                frames = 0;
                headingMagOffset = Double.NaN;
                forwardEvidence = 0;
                velocityBias = 0;
                biasLabels = 0;
                gravityReady = false;
            }
        }
        double gain = gravityReady ? Math.min(.45, dt * (source == hint ? 4 : .7)) : 1;
        for (int i = 0; i < 3; i++) gravity[i] += gain * (source[i] - gravity[i]);
        gravityReady = true;
    }

    private void calibrateForward(double sign) {
        double m = vectorNorm(axIntegral, ayIntegral, azIntegral);
        if (m < .18) return;
        double gx = gravity[0], gy = gravity[1], gz = gravity[2];
        double vertical = (axIntegral * gx + ayIntegral * gy + azIntegral * gz) / (gx * gx + gy * gy + gz * gz);
        double x = axIntegral - vertical * gx, y = ayIntegral - vertical * gy, z = azIntegral - vertical * gz;
        m = vectorNorm(x, y, z);
        if (m < .18) return;
        double gain = aligned ? .12 : 1;
        double[] cue = {sign * x / m, sign * y / m, sign * z / m};
        for (int i = 0; i < 3; i++) forward[i] += gain * (cue[i] - forward[i]);
        if (forwardEvidence == 0) frames = 0;
        forwardEvidence += m;
        aligned = forwardEvidence > .6;
    }

    private void append(double a, double b, double c, double d, double e, double f) {
        double[] row = {a, b, c, d, e, f};
        for (int i = 0; i < row.length; i++) {
            System.arraycopy(window[i], 1, window[i], 0, VelocityModel.WINDOW - 1);
            window[i][VelocityModel.WINDOW - 1] = (float) row[i];
        }
        if (frames < VelocityModel.WINDOW) frames++;
    }

    public static double wrap(double angle) { return Math.atan2(Math.sin(angle), Math.cos(angle)); }
    static double clamp(double x, double a, double b) { return Math.max(a, Math.min(x, b)); }
    private static double norm(float[] v) { return vectorNorm(v[0], v[1], v[2]); }
    private static double vectorNorm(double x, double y, double z) { return Math.sqrt(x * x + y * y + z * z); }
}
