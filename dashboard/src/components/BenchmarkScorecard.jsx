export default function BenchmarkScorecard({ report, state }) {
  if (state !== 'ready') {
    return (
      <section className="rounded-lg border border-slate-200 bg-white p-5 text-slate-700" aria-live="polite">
        <h2 className="mb-2 text-base font-semibold text-slate-900">Engine benchmark</h2>
        <p className="text-sm">{state === 'loading'
          ? 'Loading the local benchmark report.'
          : 'No engine report is loaded. Start the dashboard server with --report and a generated metrics file.'}</p>
      </section>
    );
  }

  const fmt = (value, digits = 2) => Number.isFinite(value) ? value.toFixed(digits) : 'Unavailable';
  const full = report.results['Full engine'];
  return (
    <section className="rounded-lg border border-slate-200 bg-white p-5 text-slate-800">
      <h2 className="text-lg font-semibold text-slate-950">Engine benchmark · {report.drive}</h2>
      <p className="mt-2 text-sm">
        {report.outage_duration_s}s outage from {report.outage_start_s}s · {report.distance_travelled_m} m travelled
        {' · '}p95 IMU step {fmt(report.p95_imu_step_ms)} ms on the benchmark host
      </p>
      <p className="mb-4 mt-1 text-sm text-slate-600">
        {report.reference} · {report.offline_map ? `Offline map ${report.offline_map}` : 'Offline map unavailable'}
      </p>
      <p className="mb-4 border-b border-slate-200 pb-3 text-sm font-medium">
        {full.drift_pct == null ? 'Full-engine drift is ineligible for percentage scoring.' :
          `Full-engine drift ${fmt(full.drift_pct)}% · ${full.passed_sih_budget ? 'met' : 'missed'} the <10% target`}
      </p>
      <div className="overflow-x-auto">
        <table className="w-full text-left text-sm tabular-nums">
          <thead className="border-b border-slate-200 text-slate-700">
            <tr>{['Estimator', 'Endpoint (m)', 'Maximum (m)', 'RMSE (m)', 'Drift (%)', 'Target <10%'].map((label, i) =>
              <th key={label} scope="col" className={`whitespace-nowrap p-2 ${i === 2 || i === 3 ? 'hidden sm:table-cell' : ''}`}>{label}</th>)}</tr>
          </thead>
          <tbody className="divide-y divide-slate-100">
            {Object.entries(report.results).map(([name, result]) => <tr key={name}>
              <th scope="row" className="p-2 font-medium">{name}</th>
              <td className="p-2">{fmt(result.final_error_m)}</td>
              <td className="hidden p-2 sm:table-cell">{fmt(result.max_error_m)}</td>
              <td className="hidden p-2 sm:table-cell">{fmt(result.ate_rmse_m)}</td>
              <td className="p-2">{fmt(result.drift_pct)}</td>
              <td className="p-2">{result.passed_sih_budget === true ? 'Pass' : result.passed_sih_budget === false ? 'Fail' : 'Ineligible'}</td>
            </tr>)}
          </tbody>
        </table>
      </div>
    </section>
  );
}
