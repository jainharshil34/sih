# NavResilient

- [Android app build and installation](android/README.md)
- [SIH deliverables and verification evidence](docs/SIH_DELIVERABLES.md)
- [Shared C++ navigation engine and native edge SDK](docs/NATIVE_ENGINE.md)

NavResilient is a ground-vehicle GNSS/INS research prototype for SIH26168. The Python engine accepts IMU and GNSS observations, estimates forward motion, and can constrain its estimate with an independently supplied offline road graph. The browser dashboard plays a recorded route and displays a separate, generated benchmark report.

## Local demo

Use Python 3.11–3.13 and a Node version supported by the Vite lockfile. From the repo root:

```powershell
python -m venv .venv-sih
$navPython = ".\.venv-sih\Scripts\python.exe"
& $navPython -m pip install -r requirements.txt
npm.cmd --prefix dashboard ci
npm.cmd --prefix dashboard run build
& $navPython -m navresilient.app --report figures/deliverables/paired/metrics_S-Vw12.json
```

Open `http://127.0.0.1:8000`. Omit `--report` to use the recorded replay alone. The simulator controls run in the browser. The benchmark tab reads the metrics file from the local server. The online basemap is optional for estimation and requires internet access for rendering. The engine uses the supplied offline road network during evaluation.

After dependency setup, `./scripts/start-demo.ps1` builds the dashboard and starts the local server with the 40-second benchmark report.

## Reproduce the held-out run

Use the [official IO-VNBD dataset](https://github.com/onyekpeu/IO-VNBD) at revision `6c8ec6fb94d87fc0cc08d37378bc89a0be239025`. Place the smartphone recordings `S-Vw10.csv`, `S-Vta10.csv`, `S-Vta12.csv` and `S-Vw12.csv` and the available paired `V-Vw10.csv` and `V-Vw12.csv` in `data/IO-VNBD/`. The dataset is stored in Git LFS upstream. The input hashes are recorded in the training report. The official smartphone speed header says km/h, while the checked paired samples and position/time series indicate that the values for these drives are m/s. Paired vehicle indicated speed is converted from km/h, then interpolated on relative recording time. Where a training drive lacks paired vehicle data, smartphone GNSS speed supplies supervision.

The included offline graph is derived from the OSM map API bounding box `-2.151,52.225,-2.122,52.261`. Compare its SHA-256 with the metrics file. [Map provenance and attribution](artifacts/maps/README.md).

```powershell
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
& $navPython -m navresilient.train_master --train Vw10 Vta10 Vta12 --holdout Vw12 --epochs 25
& $navPython -m navresilient.evaluate --s-csv data/IO-VNBD/S-Vw12.csv --v-csv data/IO-VNBD/V-Vw12.csv --map artifacts/maps/worcestershire.graphml.gz --outage-start 20 --outage-len 40 --out figures/verified
& $navPython -m navresilient.profile_edge --out figures/verified/edge_host_profile.json
& $navPython -m pytest -q
```

The benchmark compares identical inputs across ablations. With `--v-csv`, the paired GNSS position serves as the reference and provides simulated 1 Hz aiding outside the blackout. The phone provides IMU input throughout. Omitting `--v-csv` uses recorded smartphone fixes, which can be sparse before the simulated outage. Consumer GNSS reference quality limits what either test can establish about lane-level accuracy. The result is endpoint error divided by reference distance travelled during blackout. Scenarios with at most 1 m of reference travel have no percentage result. The report also gives absolute error, throughput and p95 step latency. Runtime telemetry emits `uncertainty_pct` separately from measured `drift_pct`.

Older files directly under `figures/` and legacy model exports are historical artifacts. Use `figures/verified/` for the new protocol. Lane-level accuracy, physical FOG throughput, and smartphone runtime require separate field evidence.

## Edge entry points

```powershell
& $navPython -m navresilient.cli --mode stdio
& $navPython -m navresilient.cli --mode tcp --port 9090
& $navPython -m navresilient.cli --mode udp --port 9091
```

TCP and UDP bind to loopback. Each client has an isolated estimator. Use `stdio` for a trusted local device adapter and supply monotonically ordered SI-unit observations. An explicit `GNSS_LOST` event triggers dead reckoning immediately. When only fixes are available, the default timeout is 1.2 s. Model inference uses Safetensors and emits model availability in each state. Residual correction is opt-in via `--experimental-residual` because it increased drift in both held-out windows. The full benchmark tier still measures it. See [transport contract](docs/INTEGRATION.md) and [SIH roadmap](docs/SIH_ROADMAP.md).
