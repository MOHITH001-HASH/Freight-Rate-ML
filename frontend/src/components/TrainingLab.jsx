import React, { useEffect, useState } from 'react'
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { Cpu, Play, RefreshCw } from 'lucide-react'

export default function TrainingLab({ meta, onModelUpdated }) {
  const [mode, setMode] = useState('eco')
  const [filterOutliers, setFilterOutliers] = useState(true)
  const [holdoutStart, setHoldoutStart] = useState('2025-09-01')

  const [job, setJob] = useState(null)
  const [runs, setRuns] = useState([])
  const [error, setError] = useState('')

  const loadRuns = async () => {
    try {
      const res = await fetch('/api/train/runs')
      if (res.ok) {
        const data = await res.json()
        setRuns(data.runs || [])
      }
    } catch (_) {}
  }

  const checkActiveJob = async () => {
    try {
      const r = await fetch('/api/train/active')
      if (r.ok) {
        const d = await r.json()
        if (d.active && d.job) setJob(d.job)
      }
    } catch (_) {}
  }

  useEffect(() => {
    loadRuns()
    checkActiveJob()
  }, [])

  useEffect(() => {
    if (!job || (job.status !== 'queued' && job.status !== 'running')) return
    const timer = setInterval(async () => {
      try {
        const res = await fetch(`/api/train/status/${job.job_id}`)
        if (res.ok) {
          const next = await res.json()
          setJob(next)
          if (next.status === 'completed') {
            clearInterval(timer)
            await loadRuns()
            if (onModelUpdated) onModelUpdated()
          } else if (next.status === 'failed') {
            clearInterval(timer)
            setError(next.error || 'Training failed')
          }
        }
      } catch (_) {}
    }, 1500)
    return () => clearInterval(timer)
  }, [job])

  const startTraining = async () => {
    setError('')
    try {
      const res = await fetch('/api/train', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          mode,
          filter_outliers: filterOutliers,
          holdout_start: holdoutStart,
        }),
      })
      const data = await res.json()
      if (res.status === 409) { await checkActiveJob(); return }
      if (!res.ok) throw new Error(data.detail || 'Could not start training')
      setJob({ job_id: data.job_id, status: 'queued', progress: 0, message: 'Starting training...' })
    } catch (err) {
      setError(err.message)
    }
  }

  const active = meta?.active_model
  const fiData = active?.feature_importance
    ? Object.entries(active.feature_importance)
        .slice(0, 10)
        .map(([feature, importance]) => ({ feature, importance }))
    : []

  const coefData = active?.time_coefs
    ? Object.entries(active.time_coefs).map(([term, coef]) => ({ term, coef: Number(coef.toFixed(4)) }))
    : []

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 18 }}>
      <div className="grid-2">
        <div className="card">
          <h3 className="card-title">
            <span style={{ display: 'inline-flex', alignItems: 'center', gap: 8 }}>
              <Cpu size={18} /> Live Model Training Pipeline
            </span>
            <span className="badge badge-info">48,000 rows in train_test.csv</span>
          </h3>

          {error && <div className="alert alert-error">{error}</div>}

          <div className="form-grid">
            <div className="form-group">
              <label>Training Mode</label>
              <select value={mode} onChange={(e) => setMode(e.target.value)}>
                <option value="eco">Eco — Render Free Safe (&lt;512 MiB, ~15s)</option>
                <option value="fast">Fast Ensemble (1 seed × LGB/CAT/XGB, ~2m)</option>
                <option value="full">Full Production (2 seeds × LGB/CAT/XGB/MLP, ~4m)</option>
              </select>
            </div>

            <div className="form-group">
              <label>Temporal Holdout Cutoff Date</label>
              <input type="date" value={holdoutStart} onChange={(e) => setHoldoutStart(e.target.value)} />
            </div>

            <div className="form-group full" style={{ flexDirection: 'row', alignItems: 'center', gap: 10 }}>
              <input
                id="outlierChk"
                type="checkbox"
                checked={filterOutliers}
                onChange={(e) => setFilterOutliers(e.target.checked)}
                style={{ width: 16, height: 16 }}
              />
              <label htmlFor="outlierChk" style={{ fontSize: 13, color: 'var(--text)' }}>
                Filter target label outliers (0.65x–1.65x equipment-distance bounds, removes 677 corrupted loads)
              </label>
            </div>
          </div>

          <div style={{ marginTop: 14, display: 'flex', gap: 10 }}>
            <button
              type="button"
              className="btn btn-primary"
              onClick={startTraining}
              disabled={job && (job.status === 'queued' || job.status === 'running')}
            >
              <Play size={15} />
              {job && (job.status === 'queued' || job.status === 'running') ? 'Training in Progress...' : 'Train & Deploy Model Bundle'}
            </button>
            <button type="button" className="btn btn-secondary" onClick={loadRuns}>
              <RefreshCw size={15} /> Refresh Runs
            </button>
          </div>

          {job && (
            <div style={{ marginTop: 14, padding: 12, borderRadius: 8, background: 'var(--surface-alt)', border: '1px solid var(--border)' }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 13, fontWeight: 600 }}>
                <span>Job {job.job_id}: {job.status.toUpperCase()}</span>
                <span>{job.progress}%</span>
              </div>
              <div className="progress-track">
                <div className="progress-fill" style={{ width: `${job.progress}%` }} />
              </div>
              <div style={{ fontSize: 12.5, color: 'var(--muted)' }}>{job.message}</div>
            </div>
          )}
        </div>

        <div className="card">
          <h3 className="card-title">Active Deployed Bundle Summary</h3>
          {active ? (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
              <div className="grid-2">
                <div className="stat-card" style={{ padding: 12 }}>
                  <div className="stat-label">Run ID</div>
                  <div style={{ fontSize: 14, fontWeight: 700, marginTop: 4 }}>{active.run_id}</div>
                  <div className="stat-sub">{active.mode.toUpperCase()} • {active.duration_sec}s</div>
                </div>
                <div className="stat-card" style={{ padding: 12 }}>
                  <div className="stat-label">Holdout Clean RMSE</div>
                  <div className="stat-value" style={{ fontSize: 22 }}>
                    ${active.holdout_metrics?.clean_rmse?.toFixed(2) ?? 'N/A'}
                  </div>
                  <div className="stat-sub">
                    R² {active.holdout_metrics?.clean_r2?.toFixed(5) ?? 'N/A'} • MAE ${active.holdout_metrics?.clean_mae?.toFixed(2) ?? 'N/A'}
                  </div>
                </div>
              </div>
              <div style={{ fontSize: 13, color: 'var(--muted)' }}>
                Trained on <strong>{active.n_train_fit?.toLocaleString()}</strong> clean rows ({active.outliers_filtered} outliers filtered) across{' '}
                <strong>{active.model_types?.join(', ').toUpperCase()}</strong>.
              </div>
              <div className="table-wrap" style={{ maxHeight: 165, overflowY: 'auto' }}>
                <table>
                  <thead>
                    <tr>
                      <th>Temporal Ridge Basis Term</th>
                      <th style={{ textAlign: 'right' }}>Slope ($/mi)</th>
                    </tr>
                  </thead>
                  <tbody>
                    {coefData.map((c) => (
                      <tr key={c.term}>
                        <td><code>{c.term}</code></td>
                        <td style={{ textAlign: 'right', fontWeight: 600 }}>{c.coef >= 0 ? `+${c.coef}` : c.coef}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          ) : (
            <p style={{ color: 'var(--muted)' }}>No active model loaded yet.</p>
          )}
        </div>
      </div>

      {fiData.length > 0 && (
        <div className="card">
          <h3 className="card-title">Top LightGBM Residual Feature Importances (Spatial, Distance & Load Drivers)</h3>
          <div style={{ width: '100%', height: 240 }}>
            <ResponsiveContainer>
              <BarChart data={fiData} layout="vertical" margin={{ top: 4, right: 20, left: 70, bottom: 4 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2eaec" />
                <XAxis type="number" tick={{ fontSize: 11 }} />
                <YAxis type="category" dataKey="feature" tick={{ fontSize: 11 }} width={120} />
                <Tooltip />
                <Bar dataKey="importance" fill="#064A56" radius={[0, 4, 4, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      )}

      <div className="card">
        <h3 className="card-title">Training Run History (SQLite)</h3>
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Run ID</th>
                <th>Mode</th>
                <th>Outlier Filter</th>
                <th>Fit Rows</th>
                <th>Duration</th>
                <th>Clean RMSE</th>
                <th>Clean MAE</th>
                <th>Clean R²</th>
              </tr>
            </thead>
            <tbody>
              {runs.map((r) => (
                <tr key={r.run_id}>
                  <td><code>{r.run_id}</code></td>
                  <td>{r.mode.toUpperCase()}</td>
                  <td>{r.filter_outliers ? 'Yes' : 'No'}</td>
                  <td>{r.n_train_fit?.toLocaleString()}</td>
                  <td>{r.duration_sec}s</td>
                  <td style={{ fontWeight: 700 }}>${r.holdout_clean_rmse?.toFixed(2) ?? '—'}</td>
                  <td>${r.holdout_clean_mae?.toFixed(2) ?? '—'}</td>
                  <td>{r.holdout_clean_r2?.toFixed(5) ?? '—'}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  )
}
