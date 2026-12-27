# NavResilient field-test handoff

The test build is `build/android/NavResilient-field-test.apk`. It supports Android 7.0 (API 24) and newer. Use a phone with an accelerometer, gyroscope, and GNSS receiver. The build is signed with the local debug key and replaces an older NavResilient APK signed with the same key.

SHA-256 `003f03aec46097d269bd5674d3dc60c041a81b7e3acbf8e13dc7486143dbaa87`

## Prepare the route offline

The bundled snapshot covers the Worcestershire demo route. For a different site, save an authorized OSM or GraphML extract locally and make a `lat,lon` CSV with planned route points in travel order. Include points through turns, tunnels, and both approaches. The checker interpolates straight lines between supplied points, so include enough points to describe each curve.

```powershell
./.venv-sih/Scripts/python.exe -B -m scripts.prepare_android --map build/field/local-area.osm --map-only build/field/local-area.nvr.gz
./.venv-sih/Scripts/python.exe -B -m scripts.check_offline_route --route build/field/route.csv --map build/field/local-area.nvr.gz
```

Use the same `.nvr.gz` in the phone test. The check samples the route at most 5 m apart and fails if any sample is more than 25 m from a usable road segment. It measures geometric coverage. Direction, connectivity, lane choice, and stacked roads still need review. The check runs locally and prints aggregate values without coordinates. Keep private route and recording files outside version control.

On the bundled map, the Vw12 vehicle GNSS track covered 459 of 459 samples with a worst offset of 7.87 m. A deliberately displaced test route failed all 458 samples. The actual team route is still to be supplied.

## First phone run

1. Install the field-test APK, open it while parked, and grant precise location. Import the site snapshot if needed. For the offline check, turn off Wi-Fi and mobile data while keeping Location enabled.
2. Enable **Record a field test** and then **Start tracking**. Obtain an outdoor GNSS fix and keep the phone mounted through the aided approach. Start an independent position reference and record a shared timing marker or establish alignment from the initial aided observations.
3. Use an approved test route with a natural outage or a controlled bench simulation. Capture a short outage of about 50 m and, where available, a longer outage near 1 km. Include turns and stops. Have a passenger observe the display if needed.
4. While parked, select **Stop tracking** and **Export recording**. Save to a local destination in the Android picker. The app also keeps a private copy. Delete that copy explicitly after verifying the export if you no longer need it. [Android file picker documentation](https://developer.android.com/training/data-storage/shared/documents-files#create-file)
5. Summarize the capture and compare the outage endpoint against the independent reference. Use the reference distance over the same blackout interval as the denominator. Track distance, endpoint error, drift percentage, update rate, longest output interval, and recovery for each run. Retest on a lower-end phone and then with the intended FOG and edge host.

```powershell
./.venv-sih/Scripts/python.exe -B -m scripts.check_field_capture build/field/navresilient-field.jsonl
```

The capture contains processed estimator inputs and output states at the navigation cadence, GNSS arrival and measurement times and acceptance, sensor gaps, and GNSS loss callbacks. Times are relative to capture start. The export includes precise coordinates and should be treated as sensitive. A missing footer indicates an interrupted capture. A `queue_limit` or `file_limit` footer indicates a partial capture. Android backgrounding ends the tracking session.

## Replays and paced edge execution

The frozen Vw6 and Vw8 paired-reference windows were rerun on both engines. First hidden-frame errors were 1.07–1.29 m on Android and 3.23–4.05 m on edge (AI + map). Vw8's 50 m case showed +5.16 m/s Android and +5.25 m/s edge mean speed bias. Vw6's 50 m Android estimate ended 16.87 m behind the reference along the final heading and 3.05 m to its left. In the longer Vw8 case both engines ended about 258 m left of the final reference heading, with about 89° mean course error. These observations prioritize low-speed calibration and mount/heading and road-selection robustness. They do not establish which road the estimator followed.

The 60-second, 200 Hz synthetic host run through the edge stdio CLI used the offline map and cycled through aided, inertial, and reacquired states. All 12,000 positions arrived. Seventy-four exceeded 5 ms, p99 was 3.94 ms, and the maximum was 20.57 ms. The actual FOG/target-host test still needs acquisition timestamps and representative motion. Use `scripts.check_edge_delivery --input` for a timestamped edge capture and `--require-deadlines` to make missed deadlines fail the run.

## Audit coverage

| Area | Finding and change | Evidence and remaining coverage |
|---|---|---|
| Android sensor freshness | The last position could look live after IMU delivery stopped. Unavailable motion now clears the display and resets the estimator so a fresh fix is required. Stale and future timestamps are ignored. | JVM timestamp boundary checks and an API 35 emulator sensor pause/resume passed. The final emulator export recorded one induced gap and a 3.5 s interval. Repeat on physical hardware. |
| Field capture and export | No field trace was available for diagnosis. Capture now starts by explicit opt-in, writes on a separate bounded worker, retains one private file capped at 8 MiB, and exports only to a user-selected document. | JVM checks for the cap, completion, and preservation of an existing file. An API 35 emulator run without an induced sensor pause recorded 107 steps at a mean of 10.0 Hz with a 103 ms maximum interval. The final build passed permission denial, background stop, export, and private deletion on the emulator. The APK requests coarse and precise location. |
| Offline snapshot import | Compressed input now has a 2 MiB cap alongside the decoded segment cap. Invalid flags are rejected. A successful map replacement releases the previous document grant. | JVM bundled map and malformed flag checks. The emulator rejected a malformed file and imported a valid file. The route checker passed in-coverage and rejected out-of-coverage samples. |
| Outage accuracy | Both implementations still miss the <10% drift target on at least one holdout. The diagnostics now split endpoint error along and across the reference course. | Four frozen replays per implementation, without retuning. Lane-level accuracy and generalization across mounts remain open. |
| Edge deadline | Repeated outage and recovery phases now have separate latency counts. The host still missed some deadlines. | Synthetic paced CLI run verified output and transitions. Physical FOG and target-host validation are open. |

The scope covered the Android field-test paths, local map preparation, held-out replay diagnostics, and edge stdio timing. The [deliverables evidence](SIH_DELIVERABLES.md) and [engineering roadmap](SIH_ROADMAP.md) track SIH acceptance.
