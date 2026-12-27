import json
import threading
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np
import pytest

from navresilient import app
from navresilient.contract import GNSSFix, IMUFrame, SystemStatus
from navresilient.engine import NavResilientEngine
from navresilient.ekf_ukf import NavResilientUKF, robust_cholesky
from navresilient.evaluate import score
from navresilient.io_vnbd_loader import ParsedDrive, load_vehicle_drive, load_vehicle_gnss_reference
from navresilient.mapmatching.graph_loader import OSMGraphLoader
from navresilient.server import StandaloneEdgeEngine, parse_sensor_json
from navresilient.simulate_gnss_outage import GNSSOutageSimulator


def test_stationary_error_cannot_pass_drift_budget():
    x = np.zeros(10)
    metrics = score(x + 20, x, x, x)
    assert metrics['final_error_m'] == 20
    assert metrics['drift_pct'] is None
    assert metrics['passed_sih_budget'] is None
    assert score(np.array([0, 11]), x[:2], np.array([0, 10]), x[:2])['passed_sih_budget'] is False


def test_correlated_ukf_covariance_and_unbiased_outage():
    p = np.array([[2., 1.], [1., 3.]])
    root = robust_cholesky(p)
    np.testing.assert_allclose(root.T @ root, p)
    ukf = NavResilientUKF()
    ukf.initialize(0, 0, 12, 0, ba0=-.9)
    for _ in range(20):
        ukf.predict(0, 0, use_accel_bias=False)
    assert ukf.forward_speed == pytest.approx(12)


def test_high_rate_imu_uses_model_cadence():
    engine = NavResilientEngine(fs_imu=200, enable_ai_velocity=False, enable_residual=False)
    for i in range(400):
        engine.push_imu(IMUFrame(i / 200, 0, 0, 9.81, 0, 0, 0))
    assert engine.model_stride == 20
    assert len(engine.model_acc) == 20
    assert engine.get_state().timestamp_s == pytest.approx(399 / 200)


def test_dead_reckoning_preserves_cruise_speed_without_an_observation():
    engine = NavResilientEngine(enable_ai_velocity=False, enable_residual=False, enable_map_matching=False)
    assert engine.push_gnss(GNSSFix(0, 52, -2, 100, 20, 0, 2))
    engine.mark_gnss_unavailable(0)
    for i in range(1, 201):
        state = engine.push_imu(IMUFrame(i / 10, 0, 0, 9.81, 0, 0, 0))
    assert state.speed_mps == pytest.approx(20, abs=.05)
    assert state.status == SystemStatus.GNSS_DENIED_INS


def test_outage_stream_is_seeded_and_does_not_emit_hidden_fixes():
    z = np.zeros(40)
    imu = np.zeros((40, 3))
    drive = ParsedDrive('dummy', np.arange(40) / 10, imu, imu, imu, imu, z, z, z, z, z, z)
    sim = GNSSOutageSimulator(drive, 1, 1, gnss_noise_std_m=1, seed=42)
    samples = list(sim.stream_sensors())
    assert samples == list(sim.stream_sensors())
    assert any(hidden for _, _, hidden in samples)
    assert all(fix is None for _, fix, hidden in samples if hidden)


def test_paired_vehicle_labels_do_not_wrap(tmp_path):
    path = tmp_path / 'speed.csv'
    path.write_text('Time Since Start of Day (seconds),Indicated Vehicle Speed (km/hr)\n10,0\n11,36\n')
    speed = load_vehicle_drive(path, sample_times=np.array([0, .5, 1, 2]))
    assert speed[:3].tolist() == [0, 5, 10]
    assert np.isnan(speed[3])


def test_paired_gnss_aiding_uses_only_preceding_measurements(tmp_path):
    path = tmp_path / 'vehicle.csv'
    path.write_text('Time Since Start of Day (seconds),Latitude (degrees),Longitude (degrees),Velocity (km/hr),Heading (degrees)\n'
                    '10,52,-2,36,0\n11,52.001,-2,72,0\n')
    (ref_lat, _), (fix_lat, _, speed, _) = load_vehicle_gnss_reference(path, np.array([0, 0.5, 1]))
    assert ref_lat[1] == pytest.approx(52.0005)
    assert fix_lat.tolist() == [52, 52, 52.001]
    assert speed.tolist() == [10, 10, 20]


@pytest.mark.parametrize('line', ['[]', '{"type": 2}', '{"type":"GNSS","timestamp":NaN}', '{"type":"IMU","timestamp":0}'])
def test_invalid_sensor_frames_are_rejected(line):
    assert parse_sensor_json(line) == (None, None, None)


def test_receiver_loss_and_rejected_fix_preserve_outage():
    engine = NavResilientEngine(enable_ai_velocity=False, enable_residual=False)
    assert engine.push_gnss(GNSSFix(0, 52, -2, 100, 10, 0, 2))
    engine.push_imu(IMUFrame(0, 0, 0, 9.81, 0, 0, 0))
    engine.mark_gnss_unavailable(.1)
    state = engine.push_imu(IMUFrame(.1, 0, 0, 9.81, 0, 0, 0))
    assert state.status == SystemStatus.GNSS_DENIED_INS
    assert state.drift_pct is None
    assert state.uncertainty_pct is not None
    assert not engine.push_gnss(GNSSFix(.2, 53, -2, 100, 10, 0, 2))
    assert engine.status == SystemStatus.GNSS_DENIED_INS
    assert engine.last_gnss_time == 0
    assert engine.push_gnss(GNSSFix(.3, 52.00002, -2, 100, 10, 0, 2))
    assert engine.status == SystemStatus.REACQUIRED
    assert not engine.graph_loader.edges


def test_corroborated_distant_reacquisition_keeps_published_position_continuous():
    engine = NavResilientEngine(enable_ai_velocity=False, enable_residual=False)
    assert engine.push_gnss(GNSSFix(0, 52, -2, 100, 0, 0, 2))
    original = engine.push_imu(IMUFrame(0, 0, 0, 9.81, 0, 0, 0))
    engine.mark_gnss_unavailable(.1)
    for t in (1, 2):
        assert not engine.push_gnss(GNSSFix(t, 52.005, -2, 100, 0, 0, 2))
    assert engine.push_gnss(GNSSFix(3, 52.005, -2, 100, 0, 0, 2))
    state = engine.push_imu(IMUFrame(3, 0, 0, 9.81, 0, 0, 0))
    assert state.status == SystemStatus.REACQUIRED
    assert state.latitude == pytest.approx(original.latitude, abs=0.00001)
    assert engine.ukf.position[1] > 500


def test_local_streams_are_isolated_and_reject_stale_data():
    a, b = StandaloneEdgeEngine(), StandaloneEdgeEngine()
    a.process_line('{"type":"GNSS","t":0,"lat":52,"lon":-2}')
    sample = json.dumps(IMUFrame(1, 0, 0, 9.81, 0, 0, 0).to_dict() | {'type': 'IMU'})
    assert a.process_line(sample).status == SystemStatus.GNSS_LOCKED
    assert b.process_line(sample).status == SystemStatus.INITIALIZING
    assert a.process_line(sample) is None
    with pytest.raises(ValueError, match='loopback'):
        a.run_tcp_server(host='0.0.0.0')


def test_dashboard_requires_build_and_only_serves_explicit_report(tmp_path, monkeypatch):
    monkeypatch.setattr(app, 'DASHBOARD', tmp_path)
    with pytest.raises(ValueError, match='Dashboard build missing'):
        app.make_server(0)
    (tmp_path / 'index.html').write_text('<h1>Demo</h1>')
    with app.make_server(0, report={'results': {'Full engine': {}}}) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base = f'http://127.0.0.1:{server.server_port}'
        try:
            with urlopen(base + '/api/benchmark', timeout=3) as response:
                assert json.load(response) == {'results': {'Full engine': {}}}
            for request, status in ((base + '/api/drives', 404),
                                    (Request(base + '/api/benchmark', headers={'Origin':'https://example.test'}), 403)):
                with pytest.raises(HTTPError) as exc:
                    urlopen(request, timeout=3)
                assert exc.value.code == status
        finally:
            server.shutdown()
            thread.join()


def test_osm_snapshot_respects_reverse_oneway(tmp_path):
    path = tmp_path / 'roads.osm'
    path.write_text('''<osm><node id="1" lat="52" lon="-2"/><node id="2" lat="52.001" lon="-2"/>
        <way id="3"><nd ref="1"/><nd ref="2"/><tag k="highway" v="secondary"/>
        <tag k="oneway" v="-1"/></way></osm>''')
    graph = OSMGraphLoader(ref_lat=52, ref_lon=-2)
    graph.load_from_osm(path)
    assert graph.graph.has_edge('2', '1')
    assert not graph.graph.has_edge('1', '2')
