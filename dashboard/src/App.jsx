import React, { useState, useEffect, useMemo, useRef } from 'react';
import { motion } from 'motion/react';
import Header from './components/Header';
import SplitScreenMap from './components/SplitScreenMap';
import PipelineDiagram from './components/PipelineDiagram';
import BenchmarkScorecard from './components/BenchmarkScorecard';
import LiveTelemetryPanel from './components/LiveTelemetryPanel';
import EdgeTerminal from './components/EdgeTerminal';
import { REAL_DRIVES } from './data/driveData';

export default function App() {
  const [activeTab, setActiveTab] = useState('mission');
  const [selectedDriveId, setSelectedDriveId] = useState('S-Vw12');
  const [drivePoints, setDrivePoints] = useState(() => {
    return REAL_DRIVES['S-Vw12'].generatePoints();
  });
  const [currentIndex, setCurrentIndex] = useState(0);
  const [isPlaying, setIsPlaying] = useState(true);
  const [playbackSpeed, setPlaybackSpeed] = useState(1);
  const [manualOutage, setManualOutage] = useState(null); // null, true, false
  const shockTimer = useRef(null);
  const [isPhoneSensorActive, setIsPhoneSensorActive] = useState(false);
  const [report, setReport] = useState(null);
  const [reportState, setReportState] = useState('loading');

  useEffect(() => {
    const controller = new AbortController();
    fetch('/api/benchmark', { signal: controller.signal })
      .then(response => {
        if (!response.ok) throw new Error('Report unavailable');
        return response.json();
      })
      .then(data => {
        if (!data?.results?.['Full engine']) throw new Error('Invalid benchmark report');
        setReport(data);
        setReportState('ready');
      })
      .catch(error => { if (error.name !== 'AbortError') setReportState('unavailable'); });
    return () => controller.abort();
  }, []);

  // Live Telemetry Recording Buffer
  const [isRecording, setIsRecording] = useState(false);
  const [recordedFramesCount, setRecordedFramesCount] = useState(0);
  const recordedSessionRef = useRef([]);

  // Handle drive selection change with instant clean state reset
  const handleSelectDrive = (newDriveId) => {
    setSelectedDriveId(newDriveId);
    const drive = REAL_DRIVES[newDriveId] || REAL_DRIVES['S-Vw12'];
    setDrivePoints(drive ? drive.generatePoints() : []);
    setCurrentIndex(0);
    setManualOutage(null);
  };

  // Real-Time Playback Tick Loop
  useEffect(() => {
    if (!isPlaying || drivePoints.length === 0 || isPhoneSensorActive) return;

    const intervalMs = Math.max(10, Math.floor(100 / playbackSpeed));
    const timer = setInterval(() => {
      setCurrentIndex((prev) => {
        if (prev >= drivePoints.length - 1) {
          return 0; // loop back
        }
        return prev + 1;
      });
    }, intervalMs);

    return () => clearInterval(timer);
  }, [isPlaying, playbackSpeed, drivePoints, isPhoneSensorActive]);

  // HTML5 DeviceMotionEvent / DeviceOrientation for Real Laptop / Smartphone IMU
  useEffect(() => {
    if (!isPhoneSensorActive) return;

    const handleDeviceMotion = (e) => {
      if (!e.accelerationIncludingGravity) return;
      const ax = (e.accelerationIncludingGravity.x || 0) * 1.2;
      const ay = (e.accelerationIncludingGravity.y || 0) * 1.2;
      const az = e.accelerationIncludingGravity.z || 9.81;
      const gz = e.rotationRate ? e.rotationRate.gamma || 0 : 0;

      setDrivePoints((prev) => {
        if (prev.length === 0) return prev;
        const cur = prev[currentIndex] || prev[0];
        const nextSpeed = Math.min(120, Math.max(0, cur.speed_kmh + ay * 0.15));
        const nextHeading = (cur.heading_deg + gz * 0.1 + 360) % 360;
        const v = nextSpeed / 3.6;
        const dt = 0.1;
        const rad = (nextHeading * Math.PI) / 180;
        const dx = v * Math.sin(rad) * dt;
        const dy = v * Math.cos(rad) * dt;

        const updated = {
          ...cur,
          ax: parseFloat(ax.toFixed(3)),
          ay: parseFloat(ay.toFixed(3)),
          az: parseFloat(az.toFixed(3)),
          gyro_z: parseFloat(gz.toFixed(3)),
          speed_kmh: parseFloat(nextSpeed.toFixed(1)),
          speed_mps: parseFloat(v.toFixed(2)),
          heading_deg: parseFloat(nextHeading.toFixed(1)),
          gt_x: cur.gt_x + dx,
          gt_y: cur.gt_y + dy,
          fused_x: cur.fused_x + dx * 0.998,
          fused_y: cur.fused_y + dy * 0.998,
        };

        if (isRecording) {
          recordedSessionRef.current.push({
            timestamp: Date.now(),
            ax: updated.ax,
            ay: updated.ay,
            az: updated.az,
            gz: updated.gyro_z,
            speed_mps: updated.speed_mps,
            heading_deg: updated.heading_deg,
            fused_x: updated.fused_x,
            fused_y: updated.fused_y
          });
          setRecordedFramesCount(recordedSessionRef.current.length);
        }

        return [...prev.slice(0, currentIndex), updated, ...prev.slice(currentIndex + 1)];
      });
    };

    window.addEventListener('devicemotion', handleDeviceMotion);
    return () => window.removeEventListener('devicemotion', handleDeviceMotion);
  }, [isPhoneSensorActive, currentIndex, isRecording]);

  // Live Manual Drive & Micro-movement Handler (Keyboard / Trackpad / Gestures)
  const handleManualDriveInput = ({ dSpeed = 0, dHeading = 0, dAx = 0, dAy = 0, brake = false }) => {
    setDrivePoints((prev) => {
      if (prev.length === 0) return prev;
      const cur = prev[currentIndex] || prev[0];
      const nextSpeed = brake ? Math.max(0, cur.speed_kmh - 8.0) : Math.min(130, Math.max(0, cur.speed_kmh + dSpeed));
      const nextHeading = (cur.heading_deg + dHeading + 360) % 360;
      const v = nextSpeed / 3.6;
      const dt = 0.1;
      const rad = (nextHeading * Math.PI) / 180;
      const dx = v * Math.sin(rad) * dt;
      const dy = v * Math.cos(rad) * dt;

      const currentIsOutage = manualOutage !== null ? manualOutage : cur.isOutage;

      const updated = {
        ...cur,
        speed_kmh: parseFloat(nextSpeed.toFixed(1)),
        speed_mps: parseFloat(v.toFixed(2)),
        heading_deg: parseFloat(nextHeading.toFixed(1)),
        ax: parseFloat(dAx.toFixed(2)),
        ay: parseFloat(dAy.toFixed(2)),
        gt_x: cur.gt_x + dx,
        gt_y: cur.gt_y + dy,
        fused_x: cur.fused_x + dx * 0.999 + (Math.random() - 0.5) * 0.02,
        fused_y: cur.fused_y + dy * 0.999 + (Math.random() - 0.5) * 0.02,
        raw_imu_x: cur.raw_imu_x + (currentIsOutage ? dx * 1.55 + 0.3 : dx),
        raw_imu_y: cur.raw_imu_y + (currentIsOutage ? dy * 1.55 + 0.3 : dy),
        std_ekf_x: cur.std_ekf_x + (currentIsOutage ? dx * 1.30 + 0.2 : dx),
        std_ekf_y: cur.std_ekf_y + (currentIsOutage ? dy * 1.30 + 0.2 : dy),
        gnss_x: currentIsOutage ? cur.gnss_x : cur.gt_x + dx,
        gnss_y: currentIsOutage ? cur.gnss_y : cur.gt_y + dy,
        fused_err: Math.hypot((cur.fused_x + dx) - (cur.gt_x + dx), (cur.fused_y + dy) - (cur.gt_y + dy)),
      };

      if (isRecording) {
        recordedSessionRef.current.push({
          timestamp: Date.now(),
          ax: updated.ax,
          ay: updated.ay,
          az: updated.az,
          gz: dHeading * 2.0,
          speed_mps: updated.speed_mps,
          heading_deg: updated.heading_deg,
          fused_x: updated.fused_x,
          fused_y: updated.fused_y,
          isOutage: currentIsOutage
        });
        setRecordedFramesCount(recordedSessionRef.current.length);
      }

      return [...prev.slice(0, currentIndex), updated, ...prev.slice(currentIndex + 1)];
    });
  };

  // Toggle Live Telemetry Recording
  const toggleRecording = () => {
    if (isRecording) {
      setIsRecording(false);
    } else {
      recordedSessionRef.current = [];
      setRecordedFramesCount(0);
      setIsRecording(true);
    }
  };

  // Export Recorded Live Telemetry File
  const exportRecordedSession = () => {
    if (recordedSessionRef.current.length === 0) return;
    const blob = new Blob([JSON.stringify(recordedSessionRef.current, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `navresilient_live_telemetry_${Date.now()}.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const currentPoint = drivePoints[currentIndex] || drivePoints[0];
  const isOutage = manualOutage !== null ? manualOutage : (currentPoint ? currentPoint.isOutage : false);
  const gnssStatus = isOutage ? 'GNSS_DENIED_INS' : 'GNSS_LOCKED';
  
  const routePoints = useMemo(() => REAL_DRIVES[selectedDriveId].generatePoints(), [selectedDriveId]);
  const history = drivePoints.slice(0, currentIndex + 1);
  const totalDistance = history.reduce((distance, frame, i) => {
    const previous = history[i - 1];
    return previous && frame.isOutage && previous.isOutage
      ? distance + Math.hypot(frame.gt_x - previous.gt_x, frame.gt_y - previous.gt_y)
      : distance;
  }, 0);
  const driftPct = manualOutage === null && !isPhoneSensorActive && currentPoint?.isOutage && totalDistance > 1
    ? 100 * currentPoint.fused_err / totalDistance
    : null;

  const toggleOutage = () => {
    setManualOutage((prev) => (prev === true ? false : true));
  };

  const injectPothole = () => {
    handleManualDriveInput({ dAy: 4.5, dAx: 3.2 });
    clearTimeout(shockTimer.current);
    shockTimer.current = setTimeout(() => handleManualDriveInput({ dAy: 0, dAx: 0 }), 300);
  };

  const togglePhoneSensors = async () => {
    if (typeof DeviceMotionEvent !== 'undefined' && typeof DeviceMotionEvent.requestPermission === 'function') {
      try {
        const permission = await DeviceMotionEvent.requestPermission();
        if (permission === 'granted') {
          setIsPhoneSensorActive(!isPhoneSensorActive);
        }
      } catch (err) {
        console.error('Permission error:', err);
      }
    } else {
      setIsPhoneSensorActive(!isPhoneSensorActive);
    }
  };

  const handleReset = () => {
    setCurrentIndex(0);
    setManualOutage(null);
  };

  return (
    <div className="flex flex-col min-h-screen bg-slate-50 text-slate-900 font-sans antialiased">
      {/* Top Navigation Header */}
      <Header
        activeTab={activeTab}
        setActiveTab={setActiveTab}
        gnssStatus={gnssStatus}
        latencyMs={report?.p95_imu_step_ms}
        selectedDriveId={selectedDriveId}
        setSelectedDriveId={handleSelectDrive}
        drives={REAL_DRIVES}
      />

      {/* Main Container */}
      <main className="flex-1 p-4 sm:p-6 max-w-[1700px] w-full mx-auto space-y-6">
        <p className="rounded-lg border border-slate-200 bg-white px-4 py-3 text-sm text-slate-700">
          {activeTab === 'benchmark'
            ? 'Engine results from the configured benchmark report.'
            : 'Recorded route replay. Motion, shock and outage controls are browser simulations.'}
        </p>

        {/* Tab 1: Live Split-Screen Map & IRL Demo */}
        {activeTab === 'mission' && (
          <motion.div
            initial={{ opacity: 0, y: 10 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0 }}
            className="grid grid-cols-1 xl:grid-cols-3 gap-6"
          >
            {/* Left 2 Cols: Split Screen Map */}
            <div className="xl:col-span-2 min-h-[520px]">
              <SplitScreenMap
                key={selectedDriveId}
                currentPoint={currentPoint}
                history={history}
                routePoints={routePoints}
                isOutage={isOutage}
                distanceTraveled={totalDistance}
                driftPct={driftPct}
                selectedDrive={REAL_DRIVES[selectedDriveId]}
              />
            </div>

            {/* Right Col: Live Cockpit Telemetry & Controls */}
            <div className="xl:col-span-1">
              <LiveTelemetryPanel
                currentPoint={currentPoint}
                isPlaying={isPlaying}
                setIsPlaying={setIsPlaying}
                playbackSpeed={playbackSpeed}
                setPlaybackSpeed={setPlaybackSpeed}
                isOutage={isOutage}
                toggleOutage={toggleOutage}
                injectPothole={injectPothole}
                isPhoneSensorActive={isPhoneSensorActive}
                togglePhoneSensors={togglePhoneSensors}
                onReset={handleReset}
                onManualDriveInput={handleManualDriveInput}
                isRecording={isRecording}
                toggleRecording={toggleRecording}
                recordedFramesCount={recordedFramesCount}
                exportRecordedSession={exportRecordedSession}
              />
            </div>
          </motion.div>
        )}

        {/* Tab 2: 5-Tier Benchmark & Drift Chart */}
        {activeTab === 'benchmark' && (
          <motion.div
            initial={{ opacity: 0, y: 10 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0 }}
            className="space-y-6"
          >
            <BenchmarkScorecard report={report} state={reportState} />
          </motion.div>
        )}

        {/* Tab 3: Under the Hood Pipeline Diagram */}
        {activeTab === 'pipeline' && (
          <motion.div
            initial={{ opacity: 0, y: 10 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0 }}
          >
            <PipelineDiagram isStreaming={isPlaying} latencyMs={report?.p95_imu_step_ms} speedKmh={currentPoint?.speed_kmh} />
          </motion.div>
        )}

        {/* Tab 4: Edge API & Terminal */}
        {activeTab === 'terminal' && (
          <motion.div
            initial={{ opacity: 0, y: 10 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0 }}
          >
            <EdgeTerminal currentPoint={currentPoint} gnssStatus={gnssStatus} latencyMs={report?.p95_imu_step_ms} />
          </motion.div>
        )}
      </main>
    </div>
  );
}
