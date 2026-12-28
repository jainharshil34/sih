package org.navresilient.app;

import android.Manifest;
import android.app.Activity;
import android.app.AlertDialog;
import android.content.Intent;
import android.content.pm.PackageManager;
import android.content.res.Configuration;
import android.os.Bundle;
import android.os.SystemClock;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.Paint;
import android.graphics.Path;
import android.graphics.Typeface;
import android.content.res.ColorStateList;
import android.view.View;
import android.view.WindowManager;
import android.widget.Button;
import android.widget.CheckBox;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.TextView;
import java.io.File;
import java.io.FileInputStream;
import java.io.IOException;
import java.io.OutputStream;
import java.util.Locale;
import org.navresilient.core.Navigator;
import org.navresilient.core.RoadMap;
import org.navresilient.core.NativeNavigator;

/** Driver-facing, offline-only navigation monitor. Start and map selection are parked actions. */
public final class MainActivity extends Activity {
    private static final int LOCATION = 1, IMPORT_MAP = 2, EXPORT_CAPTURE = 3;
    private TextView mode, speed, detail, feedback;
    private Button tracking, selectMap;
    private CheckBox capture;
    private TextView captureStatus;
    private Button exportCapture, deleteCapture;
    private boolean exporting;
    private final Runnable refreshCapture = this::updateCaptureControls;
    private MapView mapView;
    private int surface, ink, muted, primary, onPrimary, road, mapSurface;
    private byte[] velocityModel;
    private RoadMap roadMap;
    private SensorSession session;
    private int generation;
    private boolean ready;
    private double measuredRate, rateStart;
    private int rateFrames;

    @Override public void onCreate(Bundle state) {
        super.onCreate(state);
        boolean dark = (getResources().getConfiguration().uiMode & Configuration.UI_MODE_NIGHT_MASK)
            == Configuration.UI_MODE_NIGHT_YES;
        surface = dark ? 0xff14201f : 0xfff4f8f5; ink = dark ? 0xffedf9f4 : 0xff152520;
        muted = dark ? 0xffa7c3b7 : 0xff425d51; primary = dark ? 0xff8ad9b7 : 0xff08634c;
        onPrimary = dark ? 0xff00382a : Color.WHITE;
        mapSurface = dark ? 0xff1d302a : 0xffe3eee7;
        road = dark ? 0xff537366 : 0xff9bb6a6;
        getWindow().setStatusBarColor(surface);
        getWindow().setNavigationBarColor(dark ? 0xff14201f : 0xff152520);
        getWindow().getDecorView().setSystemUiVisibility(dark ? 0 : View.SYSTEM_UI_FLAG_LIGHT_STATUS_BAR);
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        createLayout();
        new Thread(() -> {
            byte[] model = null;
            RoadMap map = null;
            try (java.io.InputStream input = getAssets().open("velocity.bin");
                 java.io.ByteArrayOutputStream packed = new java.io.ByteArrayOutputStream()) {
                byte[] chunk = new byte[4096];
                int count;
                while ((count = input.read(chunk)) != -1 && packed.size() + count <= 1024 * 1024)
                    packed.write(chunk, 0, count);
                if (count != -1) throw new IOException("Velocity model exceeds size limit");
                byte[] bytes = packed.toByteArray();
                try (NativeNavigator check = new NativeNavigator(bytes, null)) { model = bytes; }
            } catch (IOException | IllegalArgumentException | LinkageError e) {
                android.util.Log.e("NavResilient", "Cannot load packaged model or native engine", e);
            }
            try { map = new RoadMap(getAssets().open("roads.nvr.gz")); }
            catch (IOException e) { android.util.Log.w("NavResilient", "Cannot load packaged map", e); }
            String savedMap = getPreferences(MODE_PRIVATE).getString("offlineMap", null);
            if (savedMap != null && "content".equals(android.net.Uri.parse(savedMap).getScheme())) {
                try (java.io.InputStream in = getContentResolver().openInputStream(android.net.Uri.parse(savedMap))) {
                    if (in != null) map = new RoadMap(in);
                } catch (IOException | SecurityException | IllegalArgumentException e) {
                    android.util.Log.w("NavResilient", "Saved map unavailable; retaining bundled map");
                }
            }
            final byte[] loadedModel = model;
            final RoadMap loadedMap = map;
            runOnUiThread(() -> {
                if (isDestroyed()) return;
                velocityModel = loadedModel;
                roadMap = loadedMap;
                ready = loadedModel != null;
                tracking.setEnabled(ready);
                selectMap.setEnabled(true);
                feedback.setText(ready ? "Mount the phone and start tracking while parked."
                    : "The bundled velocity model is missing or invalid. Reinstall the app.");
            });
        }, "load-offline-assets").start();
    }

    private void createLayout() {
        ScrollView scroll = new ScrollView(this);
        scroll.setFillViewport(true);
        scroll.setBackgroundColor(surface);
        LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        int margin = dp(20);
        root.setPadding(margin, dp(28), margin, dp(24));
        if (android.os.Build.VERSION.SDK_INT >= 30) {
            root.setPadding(margin, dp(16), margin, dp(16));
            scroll.setOnApplyWindowInsetsListener((v, insets) -> {
                android.graphics.Insets inset = insets.getInsets(android.view.WindowInsets.Type.systemBars()
                    | android.view.WindowInsets.Type.displayCutout());
                v.setPadding(inset.left, inset.top, inset.right, inset.bottom);
                return insets;
            });
        }
        scroll.addView(root);
        TextView app = label("NavResilient", 22, true);
        root.addView(app);
        mode = label("Tracking stopped", 26, true);
        add(root, mode, 16);
        speed = label("— km/h", 36, true);
        speed.setTextColor(primary);
        add(root, speed, 2);
        detail = label("Position updates stay on this phone.", 14, false);
        add(root, detail, 3);
        mapView = new MapView();
        LinearLayout.LayoutParams mapSize = new LinearLayout.LayoutParams(-1, dp(255));
        mapSize.topMargin = dp(16);
        root.addView(mapView, mapSize);
        TextView attribution = label("Offline road data © OpenStreetMap contributors", 12, false);
        add(root, attribution, 5);
        feedback = label("Loading the offline model and road data…", 14, false);
        feedback.setAccessibilityLiveRegion(View.ACCESSIBILITY_LIVE_REGION_POLITE);
        add(root, feedback, 12);
        tracking = button("Start tracking", true);
        tracking.setEnabled(false);
        tracking.setOnClickListener(v -> {
            if (session != null) stopTracking();
            else if (checkSelfPermission(Manifest.permission.ACCESS_FINE_LOCATION) == PackageManager.PERMISSION_GRANTED)
                startTracking();
            else requestPermissions(new String[] {Manifest.permission.ACCESS_FINE_LOCATION,
                Manifest.permission.ACCESS_COARSE_LOCATION}, LOCATION);
        });
        add(root, tracking, 12);
        selectMap = button("Import offline roads", false);
        selectMap.setEnabled(false);
        selectMap.setOnClickListener(v -> {
            Intent pick = new Intent(Intent.ACTION_OPEN_DOCUMENT).setType("*/*").addCategory(Intent.CATEGORY_OPENABLE);
            startActivityForResult(pick, IMPORT_MAP);
        });
        add(root, selectMap, 8);
        capture = new CheckBox(this);
        capture.setText("Record a field test");
        capture.setTextColor(ink);
        capture.setButtonTintList(new ColorStateList(
            new int[][] { {-android.R.attr.state_enabled}, {android.R.attr.state_checked}, {} },
            new int[] { muted, primary, ink }));
        capture.setMinHeight(dp(48));
        add(root, capture, 16);
        captureStatus = label("Optional. Saves motion and precise location privately on this phone.", 14, false);
        captureStatus.setAccessibilityLiveRegion(View.ACCESSIBILITY_LIVE_REGION_POLITE);
        add(root, captureStatus, 2);
        exportCapture = button("Export recording", false);
        exportCapture.setOnClickListener(v -> startActivityForResult(new Intent(Intent.ACTION_CREATE_DOCUMENT)
            .setType("application/octet-stream").addCategory(Intent.CATEGORY_OPENABLE)
            .putExtra(Intent.EXTRA_TITLE, "navresilient-field.jsonl"), EXPORT_CAPTURE));
        add(root, exportCapture, 8);
        deleteCapture = button("Delete private recording", false);
        deleteCapture.setOnClickListener(v -> new AlertDialog.Builder(this).setTitle("Delete private recording?")
            .setMessage("Any exported copy stays where you saved it.")
            .setNegativeButton("Cancel", null).setPositiveButton("Delete", (dialog, which) -> {
                if (!FieldRecorder.isWriting() && !exporting) {
                    captureStatus.setText(captureFile().delete() ? "Private recording deleted."
                        : "Could not delete the private recording.");
                }
                updateCaptureControls();
            }).show());
        add(root, deleteCapture, 4);
        setContentView(scroll);
        updateCaptureControls();
    }

    private File captureFile() { return new File(getFilesDir(), "navresilient-field.jsonl"); }

    private void updateCaptureControls() {
        boolean stored = captureFile().isFile();
        boolean writing = FieldRecorder.isWriting();
        boolean idle = session == null && !writing && !exporting;
        capture.setEnabled(idle && !stored);
        exportCapture.setVisibility(stored ? View.VISIBLE : View.GONE);
        deleteCapture.setVisibility(stored ? View.VISIBLE : View.GONE);
        exportCapture.setEnabled(idle && stored);
        deleteCapture.setEnabled(idle && stored);
        capture.removeCallbacks(refreshCapture);
        if (session == null && writing) capture.postDelayed(refreshCapture, 200);
    }

    private void startTracking() {
        if (!ready || session != null) return;
        FieldRecorder recorder = null;
        if (capture.isChecked()) {
            try {
                recorder = FieldRecorder.start(captureFile(), SystemClock.elapsedRealtimeNanos(), message ->
                    runOnUiThread(() -> {
                        if (isDestroyed()) return;
                        captureStatus.setText(message);
                        updateCaptureControls();
                    }));
                capture.setChecked(false);
                captureStatus.setText("Recording motion and precise location.");
            } catch (IOException e) {
                capture.setChecked(false);
                captureStatus.setText("Recording could not start. Save or delete any prior recording and try again.");
                updateCaptureControls();
                return;
            }
        }
        int active = ++generation;
        rateStart = 0; rateFrames = 0; measuredRate = 0;
        mode.setText("Waiting for GNSS");
        tracking.setText("Stop tracking");
        selectMap.setEnabled(false);
        byte[] model = velocityModel;
        byte[] roads = roadMap == null ? null : roadMap.nativeSnapshot();
        session = new SensorSession(this, () -> new NativeNavigator(model, roads), recorder, new SensorSession.Output() {
            @Override public void state(Navigator.State state) {
                runOnUiThread(() -> { if (active == generation) render(state); });
            }
            @Override public void status(String status) {
                runOnUiThread(() -> {
                    if (active != generation) return;
                    if (status.startsWith("This phone") || status.startsWith("GNSS could not")) stopTracking();
                    feedback.setText(status);
                });
            }
            @Override public void sensorGap() {
                runOnUiThread(() -> {
                    if (active != generation) return;
                    mode.setText("Motion sensors unavailable");
                    speed.setText("— km/h");
                    detail.setText("Position paused");
                    feedback.setText("Waiting for fresh motion sensor samples.");
                    rateStart = 0; rateFrames = 0; measuredRate = 0;
                    mapView.state = null;
                    mapView.invalidate();
                });
            }
        });
        updateCaptureControls();
    }

    private void stopTracking() {
        ++generation;
        if (session != null) session.close();
        session = null;
        mode.setText("Tracking stopped");
        speed.setText("— km/h");
        detail.setText("Position updates stay on this phone.");
        feedback.setText("Mount the phone and start tracking while parked.");
        mapView.state = null;
        mapView.invalidate();
        tracking.setText("Start tracking");
        selectMap.setEnabled(ready);
        updateCaptureControls();
    }

    private void render(Navigator.State state) {
        if (rateStart == 0) rateStart = state.time;
        rateFrames++;
        double duration = state.time - rateStart;
        if (duration >= 2) {
            measuredRate = (rateFrames - 1) / duration;
            rateFrames = 1; rateStart = state.time;
        }
        if (state.mode == Navigator.Mode.WAITING_FOR_GNSS) {
            mode.setText("Waiting for GNSS");
            return;
        }
        String text;
        switch (state.mode) {
            case DEAD_RECKONING: text = "Inertial tracking"; break;
            case RECOVERING: text = "Restoring GNSS"; break;
            default: text = "GNSS aided"; break;
        }
        if (!text.contentEquals(mode.getText())) {
            mode.setText(text);
            android.util.Log.i("NavResilient", "Estimator mode " + state.mode.name());
        }
        String displaySpeed = String.format(Locale.getDefault(), "%.0f km/h", state.speed * 3.6);
        if (!displaySpeed.contentEquals(speed.getText())) speed.setText(displaySpeed);
        String displayDetail = String.format(Locale.getDefault(), "%.1f Hz  |  Estimated uncertainty %.0f m",
            measuredRate, state.uncertainty);
        if (!displayDetail.contentEquals(detail.getText())) detail.setText(displayDetail);
        String cue = state.shock ? "Road shock detected" : state.calibrated ? "Mount aligned" : "Learning mount alignment";
        String aiding = state.modelUsed ? " · AI speed" : "";
        String mapCue = state.roadMatched ? " · Offline road constraint" : "";
        String newFeedback = cue + aiding + mapCue;
        if (!feedback.getText().toString().equals(newFeedback)) feedback.setText(newFeedback);
        mapView.present(state);
    }

    @Override public void onRequestPermissionsResult(int request, String[] permissions, int[] results) {
        super.onRequestPermissionsResult(request, permissions, results);
        if (request != LOCATION) return;
        if (checkSelfPermission(Manifest.permission.ACCESS_FINE_LOCATION) == PackageManager.PERMISSION_GRANTED)
            startTracking();
        else feedback.setText("Enable precise location in Android Settings to start tracking.");
    }

    @Override protected void onActivityResult(int request, int result, Intent data) {
        super.onActivityResult(request, result, data);
        if (request == EXPORT_CAPTURE && result == RESULT_OK && data != null && data.getData() != null) {
            exportCapture(data.getData());
            return;
        }
        if (request != IMPORT_MAP || result != RESULT_OK || data == null || data.getData() == null) return;
        android.net.Uri uri = data.getData();
        if (!"content".equals(uri.getScheme())) {
            feedback.setText("Choose a road snapshot through the Android file picker.");
            return;
        }
        tracking.setEnabled(false);
        selectMap.setEnabled(false);
        feedback.setText("Loading offline roads…");
        new Thread(() -> {
            RoadMap imported = null;
            try (java.io.InputStream in = getContentResolver().openInputStream(uri)) {
                if (in != null) imported = new RoadMap(in);
            } catch (IOException | SecurityException | IllegalArgumentException e) {
                android.util.Log.w("NavResilient", "Cannot import road snapshot");
            }
            final RoadMap loaded = imported;
            runOnUiThread(() -> {
                if (isDestroyed()) return;
                String message = "This file could not be imported. Choose a NavResilient .nvr.gz snapshot.";
                if (loaded != null) {
                    roadMap = loaded;
                    try {
                        getContentResolver().takePersistableUriPermission(uri, Intent.FLAG_GRANT_READ_URI_PERMISSION);
                        android.content.SharedPreferences prefs = getPreferences(MODE_PRIVATE);
                        String previous = prefs.getString("offlineMap", null);
                        prefs.edit().putString("offlineMap", uri.toString()).apply();
                        if (previous != null && !previous.equals(uri.toString())) {
                            try {
                                getContentResolver().releasePersistableUriPermission(android.net.Uri.parse(previous),
                                    Intent.FLAG_GRANT_READ_URI_PERMISSION);
                            } catch (SecurityException ignored) { /* The provider already revoked it. */ }
                        }
                        message = "Offline roads loaded. This map will be used next time.";
                    } catch (SecurityException e) {
                        message = "Offline roads loaded for this app session.";
                    }
                }
                feedback.setText(message);
                tracking.setEnabled(ready);
                selectMap.setEnabled(true);
            });
        }, "import-roads").start();
    }

    private void exportCapture(android.net.Uri uri) {
        if (!"content".equals(uri.getScheme()) || session != null || FieldRecorder.isWriting() || exporting) return;
        final FileInputStream source;
        try { source = new FileInputStream(captureFile()); }
        catch (IOException e) { captureStatus.setText("No private recording is available."); return; }
        exporting = true;
        captureStatus.setText("Exporting recording…");
        updateCaptureControls();
        new Thread(() -> {
            try (FileInputStream in = source; OutputStream out = getContentResolver().openOutputStream(uri, "wt")) {
                if (out == null) throw new IOException("Document unavailable");
                byte[] buffer = new byte[8192];
                int count;
                while ((count = in.read(buffer)) != -1) out.write(buffer, 0, count);
                out.flush();
            } catch (IOException | SecurityException | IllegalArgumentException e) {
                runOnUiThread(() -> exportFinished(false));
                return;
            }
            runOnUiThread(() -> exportFinished(true));
        }, "export-field-recording").start();
    }

    private void exportFinished(boolean saved) {
        if (isDestroyed()) return;
        exporting = false;
        captureStatus.setText(saved ? "Recording exported. The private copy is still on this phone."
            : "Export failed. The private copy is still available. Choose a different location.");
        updateCaptureControls();
    }

    @Override protected void onResume() {
        super.onResume();
        updateCaptureControls();
    }

    @Override protected void onStop() {
        super.onStop();
        if (session != null) {
            stopTracking();
            feedback.setText("Tracking stopped when the app left the foreground.");
        }
    }

    private int dp(float n) { return Math.round(n * getResources().getDisplayMetrics().density); }
    private TextView label(String text, int sp, boolean strong) {
        TextView view = new TextView(this);
        view.setText(text); view.setTextSize(sp); view.setTextColor(strong ? ink : muted);
        if (strong) view.setTypeface(Typeface.DEFAULT, Typeface.BOLD);
        return view;
    }
    private void add(LinearLayout group, View v, int top) {
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(-1, -2);
        lp.topMargin = dp(top); group.addView(v, lp);
    }
    private Button button(String name, boolean main) {
        Button view = new Button(this);
        view.setText(name); view.setAllCaps(false); view.setMinHeight(dp(52));
        view.setTextColor(main ? onPrimary : ink);
        view.setBackgroundTintList(ColorStateList.valueOf(main ? primary : mapSurface));
        return view;
    }

    private final class MapView extends View {
        private final Paint paint = new Paint(Paint.ANTI_ALIAS_FLAG);
        private final Path pointer = new Path();
        private final java.util.ArrayList<RoadMap.Segment> nearby = new java.util.ArrayList<>();
        private RoadMap cachedMap;
        private double cacheLat, cacheLon, cacheHeight, cacheWidth;
        private double fromLat, fromLon, fromHeading, displayLat, displayLon, displayHeading;
        private long transitionStart;
        private int transitionMillis;
        Navigator.State state;
        MapView() { super(MainActivity.this); setContentDescription("Offline road map. Waiting for position."); }

        void present(Navigator.State next) {
            long now = SystemClock.uptimeMillis();
            if (state == null) {
                displayLat = next.latitude;
                displayLon = next.longitude;
                displayHeading = next.heading;
            } else {
                interpolate(now);
            }
            fromLat = displayLat;
            fromLon = displayLon;
            fromHeading = displayHeading;
            transitionStart = now;
            transitionMillis = next.mode == Navigator.Mode.RECOVERING ? 250 : 100;
            state = next;
            invalidate();
        }

        private boolean interpolate(long now) {
            double progress = Math.min(1, (now - transitionStart) / (double) transitionMillis);
            displayLat = fromLat + progress * (state.latitude - fromLat);
            displayLon = fromLon + progress * longitudeDifference(state.longitude, fromLon);
            displayHeading = fromHeading + progress * Math.IEEEremainder(state.heading - fromHeading, 2 * Math.PI);
            return progress < 1;
        }

        @Override protected void onDraw(Canvas canvas) {
            super.onDraw(canvas);
            canvas.drawColor(mapSurface);
            if (state == null) {
                message(canvas, "Awaiting GNSS fix");
                return;
            }
            if (interpolate(SystemClock.uptimeMillis())) postInvalidateOnAnimation();
            float cx = getWidth() / 2f, cy = getHeight() / 2f;
            double scale = dp(1) / 1.35;
            double north = RoadMap.METRES_PER_DEGREE * scale;
            double east = north * Math.cos(Math.toRadians(displayLat));
            paint.setColor(road); paint.setStrokeWidth(dp(2));
            boolean covered = false;
            updateRoadCache(cy / north, cx / Math.max(east, .01));
            for (RoadMap.Segment s : nearby) {
                float x = (float) (cx + longitudeDifference(s.lon1, displayLon) * east);
                float y = (float) (cy - (s.lat1 - displayLat) * north);
                float x2 = (float) (cx + longitudeDifference(s.lon2, displayLon) * east);
                float y2 = (float) (cy - (s.lat2 - displayLat) * north);
                if (Math.max(x, x2) < 0 || Math.min(x, x2) > getWidth() ||
                    Math.max(y, y2) < 0 || Math.min(y, y2) > getHeight()) continue;
                canvas.drawLine(x, y, x2, y2, paint);
                covered = true;
            }
            if (!covered) message(canvas, "No offline roads nearby");
            paint.setColor(primary);
            canvas.save();
            canvas.rotate((float) Math.toDegrees(displayHeading), cx, cy);
            pointer.reset();
            pointer.moveTo(cx, cy - dp(13)); pointer.lineTo(cx + dp(8), cy + dp(9));
            pointer.lineTo(cx, cy + dp(5)); pointer.lineTo(cx - dp(8), cy + dp(9)); pointer.close();
            canvas.drawPath(pointer, paint);
            canvas.restore();
        }

        private double longitudeDifference(double lon, double centre) {
            return Math.IEEEremainder(lon - centre, 360);
        }

        private void updateRoadCache(double height, double width) {
            if (cachedMap == roadMap && Math.abs(displayLat - cacheLat) + height <= cacheHeight
                && Math.abs(longitudeDifference(displayLon, cacheLon)) + width <= cacheWidth) return;
            nearby.clear();
            cachedMap = roadMap;
            cacheLat = displayLat;
            cacheLon = displayLon;
            cacheHeight = height * 2;
            cacheWidth = width * 2;
            if (roadMap == null) return;
            for (int i = 0; i < roadMap.size(); i++) {
                RoadMap.Segment s = roadMap.segment(i);
                double a = longitudeDifference(s.lon1, cacheLon), b = longitudeDifference(s.lon2, cacheLon);
                if (Math.min(s.lat1, s.lat2) <= cacheLat + cacheHeight && Math.max(s.lat1, s.lat2) >= cacheLat - cacheHeight
                    && Math.min(a, b) <= cacheWidth && Math.max(a, b) >= -cacheWidth) nearby.add(s);
            }
        }
        private void message(Canvas canvas, String text) {
            paint.setColor(muted);
            paint.setTextSize(14 * getResources().getDisplayMetrics().scaledDensity);
            canvas.drawText(text, dp(12), getHeight() - dp(15), paint);
        }
    }
}
