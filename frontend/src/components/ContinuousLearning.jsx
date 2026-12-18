import React, { useEffect, useState } from 'react'
import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import {
  AlertCircle,
  CheckCircle2,
  Download,
  FileText,
  History,
  Paperclip,
  Play,
  Plus,
  RotateCcw,
  Upload,
} from 'lucide-react'

const REASON_OPTIONS = [
  'Fuel Surcharge Shift',
  'Seasonal Capacity Crunch',
  'Holiday / Quarter-End Surge',
  'New Lane Expansion',
  'Carrier Contract Reset',
  'Weather Disruption',
  'Data Pipeline Issue',
]

export default function ContinuousLearning({ onModelUpdated }) {
  const [statusData, setStatusData] = useState(null)
  const [file, setFile] = useState(null)
  const [auditing, setAuditing] = useState(false)
  const [currentAudit, setCurrentAudit] = useState(null)

  const [expertName, setExpertName] = useState('Pricing Operations')
  const [reasonTags, setReasonTags] = useState([])
  const [customReason, setCustomReason] = useState('')
  const [expertNotes, setExpertNotes] = useState('')
  const [expertSaved, setExpertSaved] = useState(false)

  const [docFiles, setDocFiles] = useState([])
  const [attachedDocs, setAttachedDocs] = useState([])
  const [uploadingDocs, setUploadingDocs] = useState(false)

  const [windowPreset, setWindowPreset] = useState('10')
  const [windowMonths, setWindowMonths] = useState(10)
  const [windowPreview, setWindowPreview] = useState(null)
  const [mode, setMode] = useState('eco')
  const [filterOutliers, setFilterOutliers] = useState(true)
  const [autoPromote, setAutoPromote] = useState(true)

  const [job, setJob] = useState(null)
  const [error, setError] = useState('')
  const [notice, setNotice] = useState('')

  const loadStatus = async () => {
    try {
      const res = await fetch('/api/cl/status')
      if (res.ok) setStatusData(await res.json())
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
    loadStatus()
    checkActiveJob()
  }, [])

  useEffect(() => {
    if (!currentAudit) return
    fetch('/api/cl/window-preview', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ audit_id: currentAudit.audit_id, window_months: Number(windowMonths) || 0 }),
    })
      .then((r) => (r.ok ? r.json() : null))
      .then((d) => setWindowPreview(d))
      .catch(() => {})
  }, [currentAudit, windowMonths])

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
            setNotice('Sliding-window retraining finished and active model updated.')
            await loadStatus()
            if (onModelUpdated) onModelUpdated()
          } else if (next.status === 'failed') {
            clearInterval(timer)
            setError(next.error || 'Retraining failed')
          }
        }
      } catch (_) {}
    }, 1200)
    return () => clearInterval(timer)
  }, [job])

  const resumeAudit = async (auditId) => {
    setError('')
    try {
      const res = await fetch(`/api/cl/audit/${auditId}`)
      const data = await res.json()
      if (!res.ok) throw new Error(data.detail || 'Could not load audit')
      setCurrentAudit(data)
      if (data.expert_name) setExpertName(data.expert_name)
      if (data.reason_tags) setReasonTags(data.reason_tags)
      if (data.expert_notes) setExpertNotes(data.expert_notes)
      if (data.supporting_docs) setAttachedDocs(data.supporting_docs)
      if (data.recommended_window_months !== null && data.recommended_window_months !== undefined) {
        setWindowMonths(data.recommended_window_months)
      }
      if (!data.has_pending_csv) {
        setNotice('Loaded audit metrics; original pending CSV is no longer on disk (ephemeral reset), so re-upload the CSV to retrain.')
      }
    } catch (err) {
      setError(err.message)
    }
  }

  const runAudit = async (demo = false) => {
    setError('')
    setNotice('')
    setAuditing(true)
    setExpertSaved(false)
    setAttachedDocs([])
    try {
      let res
      if (demo) {
        res = await fetch('/api/cl/audit?demo_sep_oct=true', { method: 'POST' })
      } else {
        if (!file) throw new Error('Choose a labeled CSV file first.')
        const form = new FormData()
        form.append('file', file)
        res = await fetch('/api/cl/audit', { method: 'POST', body: form })
      }
      const data = await res.json()
      if (!res.ok) throw new Error(data.detail || 'Audit failed')
      setCurrentAudit(data)
      await loadStatus()
    } catch (err) {
      setError(err.message)
    } finally {
      setAuditing(false)
    }
  }

  const toggleTag = (tag) => {
    setReasonTags((prev) =>
      prev.includes(tag) ? prev.filter((t) => t !== tag) : [...prev, tag]
    )
  }

  const addCustomReason = () => {
    const clean = customReason.trim()
    if (!clean) return
    if (!reasonTags.includes(clean)) {
      setReasonTags((prev) => [...prev, clean])
    }
    setCustomReason('')
  }

  const uploadSupportingDocs = async () => {
    if (!currentAudit || docFiles.length === 0) return
    setUploadingDocs(true)
    setError('')
    try {
      const form = new FormData()
      for (const f of docFiles) {
        form.append('files', f)
      }
      const res = await fetch(`/api/cl/expert-docs/${currentAudit.audit_id}`, {
        method: 'POST',
        body: form,
      })
      const data = await res.json()
      if (!res.ok) throw new Error(data.detail || 'Document upload failed')
      setAttachedDocs(data.supporting_docs || [])
      setDocFiles([])
      await loadStatus()
    } catch (err) {
      setError(err.message)
    } finally {
      setUploadingDocs(false)
    }
  }

  const saveExpertReport = async () => {
    if (!currentAudit) return
    setError('')
    try {
      const res = await fetch('/api/cl/expert-report', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          audit_id: currentAudit.audit_id,
          expert_name: expertName,
          reason_tags: reasonTags,
          expert_notes: expertNotes,
          recommended_window_months: Number(windowMonths) || 0,
        }),
      })
      if (!res.ok) throw new Error('Could not save expert diagnosis.')
      setExpertSaved(true)
      await loadStatus()
    } catch (err) {
      setError(err.message)
    }
  }

  const startRetrain = async () => {
    if (!currentAudit) return
    setError('')
    setNotice('')
    try {
      const res = await fetch('/api/cl/retrain', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          audit_id: currentAudit.audit_id,
          window_months: Number(windowMonths) || 0,
          mode,
          filter_outliers: filterOutliers,
          auto_promote: autoPromote,
        }),
      })
      const data = await res.json()
      if (res.status === 409) { await checkActiveJob(); return }
      if (!res.ok) throw new Error(data.detail || 'Could not start retraining.')
      setJob({ job_id: data.job_id, status: 'queued', progress: 0, message: 'Starting rolling-window retrain...' })
    } catch (err) {
      setError(err.message)
    }
  }

  const handleRollback = async () => {
    setError('')
    setNotice('')
    const res = await fetch('/api/cl/rollback', { method: 'POST' })
    const data = await res.json()
    if (!res.ok) {
      setError(data.detail || 'Rollback failed')
      return
    }
    setNotice(`Rolled back active model to ${data.active_run.run_id}.`)
    await loadStatus()
    if (onModelUpdated) onModelUpdated()
  }

  const handleResetMaster = async () => {
    setError('')
    setNotice('')
    const res = await fetch('/api/cl/reset-master', { method: 'POST' })
    if (res.ok) {
      setNotice('Reset master rolling dataset back to baseline Jan–Oct 2025 (48,000 rows).')
      await loadStatus()
    }
  }

  const ms = statusData?.master_summary
  const auditObj = currentAudit?.audit
  const customOnlyTags = reasonTags.filter((t) => !REASON_OPTIONS.includes(t))

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 18 }}>
      {error && <div className="alert alert-error">{error}</div>}
      {notice && <div className="alert alert-success">{notice}</div>}

      <div className="card">
        <div className="card-title">
          <span style={{ display: 'inline-flex', alignItems: 'center', gap: 8 }}>
            <History size={18} /> Rolling Labeled Master Dataset &amp; Model Governance
          </span>
          <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
            <a className="btn btn-secondary" href="/api/cl/export-bundle" style={{ textDecoration: 'none', padding: '7px 12px', fontSize: 12.5 }}>
              <Download size={14} /> Export Model Bundle
            </a>
            {statusData?.can_rollback && (
              <button type="button" className="btn btn-secondary" onClick={handleRollback} style={{ padding: '7px 12px', fontSize: 12.5 }}>
                <RotateCcw size={14} /> Rollback Previous Model
              </button>
            )}
            <button type="button" className="btn btn-secondary" onClick={handleResetMaster} style={{ padding: '7px 12px', fontSize: 12.5 }}>
              Reset Master (Jan–Oct)
            </button>
          </div>
        </div>
        {ms && (
          <div style={{ display: 'flex', gap: 16, flexWrap: 'wrap', alignItems: 'center', fontSize: 13 }}>
            <span>
              Active Window: <strong>{ms.start_date}</strong> → <strong>{ms.end_date}</strong> ({ms.total_rows.toLocaleString()} loads across {ms.months.length} months)
            </span>
            <div style={{ display: 'flex', gap: 5, flexWrap: 'wrap' }}>
              {ms.months.map((m) => (
                <span key={m.month} className="badge badge-info">
                  {m.month} ({m.count.toLocaleString()})
                </span>
              ))}
            </div>
          </div>
        )}
      </div>

      {/* Step 1: Upload Actuals & Error Audit */}
      <div className="card">
        <h3 className="card-title">
          <span style={{ display: 'inline-flex', alignItems: 'center', gap: 8 }}>
            <Upload size={18} /> Step 1: Upload Completed Period Actuals &amp; Run Drift Audit
          </span>
          {currentAudit && (
            <div style={{ display: 'flex', gap: 6 }}>
              <span className="badge badge-info">
                Provided: {auditObj?.monthly?.length || 0} mo ({auditObj?.overall?.date_range?.[0]} → {auditObj?.overall?.date_range?.[1]})
              </span>
              <span className="badge badge-success">Audit: {currentAudit.audit_id}</span>
            </div>
          )}
        </h3>
        <p style={{ marginTop: 0, fontSize: 13, color: 'var(--muted)' }}>
          Upload any labeled CSV containing actual <code>posted_rate</code> values (1 month, 2 months, 12 months, or a full new year).
          The active model scores these loads first to diagnose where and why predictions drifted before retraining.
        </p>
        <div style={{ display: 'flex', gap: 12, flexWrap: 'wrap', alignItems: 'center' }}>
          <input
            type="file"
            accept=".csv"
            onChange={(e) => setFile(e.target.files?.[0] || null)}
            style={{ padding: 8, border: '1px dashed var(--border)', borderRadius: 8, background: 'var(--surface-alt)' }}
          />
          <button type="button" className="btn btn-primary" disabled={!file || auditing} onClick={() => runAudit(false)}>
            <Play size={15} /> {auditing ? 'Auditing...' : 'Upload Actuals & Audit Errors'}
          </button>
          <button type="button" className="btn btn-secondary" disabled={auditing} onClick={() => runAudit(true)}>
            Load Demo Actuals (Sep–Oct 2025)
          </button>
        </div>

        {auditObj && (
          <div style={{ marginTop: 18, display: 'flex', flexDirection: 'column', gap: 14 }}>
            <div className="grid-4">
              <div className="stat-card">
                <div className="stat-label">Clean RMSE</div>
                <div className="stat-value">${auditObj.overall.clean_rmse}</div>
                <div className="stat-sub">All-row RMSE: ${auditObj.overall.all_rmse}</div>
              </div>
              <div className="stat-card">
                <div className="stat-label">Clean MAE</div>
                <div className="stat-value">${auditObj.overall.clean_mae}</div>
                <div className="stat-sub">MAPE: {auditObj.overall.clean_mape_pct}%</div>
              </div>
              <div className="stat-card">
                <div className="stat-label">Mean Bias (Act - Pred)</div>
                <div className="stat-value">{auditObj.overall.clean_bias >= 0 ? `+$${auditObj.overall.clean_bias}` : `-$${Math.abs(auditObj.overall.clean_bias)}`}</div>
                <div className="stat-sub">R²: {auditObj.overall.clean_r2}</div>
              </div>
              <div className="stat-card">
                <div className="stat-label">Quality Issues Flagged</div>
                <div className="stat-value">{auditObj.data_quality.negative_weights + auditObj.data_quality.target_outliers}</div>
                <div className="stat-sub">
                  {auditObj.data_quality.negative_weights} neg wt • {auditObj.data_quality.target_outliers} outliers
                </div>
              </div>
            </div>

            <div className="alert alert-warn" style={{ marginBottom: 0 }}>
              <div style={{ fontWeight: 700, marginBottom: 4, display: 'flex', alignItems: 'center', gap: 6 }}>
                <AlertCircle size={16} /> Automated Drift &amp; Data-Quality Diagnostics
              </div>
              <ul style={{ margin: '4px 0 0 18px', padding: 0 }}>
                {auditObj.diagnostics.map((d, idx) => (
                  <li key={idx} style={{ marginBottom: 2 }}>{d}</li>
                ))}
              </ul>
            </div>

            <div className="grid-2">
              <div style={{ border: '1px solid var(--border)', borderRadius: 10, padding: 12 }}>
                <div style={{ fontSize: 13, fontWeight: 700, color: 'var(--primary)', marginBottom: 8 }}>
                  Error by Month (MAE &amp; Bias)
                </div>
                <div style={{ width: '100%', height: 210 }}>
                  <ResponsiveContainer>
                    <BarChart data={auditObj.monthly}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#e2eaec" />
                      <XAxis dataKey="month" tick={{ fontSize: 11 }} />
                      <YAxis tick={{ fontSize: 11 }} />
                      <Tooltip />
                      <Bar dataKey="mae" name="Clean MAE ($)" fill="#064A56" />
                      <Bar dataKey="bias" name="Mean Bias ($)" fill="#D97706" />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>

              <div style={{ border: '1px solid var(--border)', borderRadius: 10, padding: 12 }}>
                <div style={{ fontSize: 13, fontWeight: 700, color: 'var(--primary)', marginBottom: 8 }}>
                  Top High-Error Lanes
                </div>
                <div className="table-wrap">
                  <table>
                    <thead>
                      <tr>
                        <th>Lane</th>
                        <th>Loads</th>
                        <th>MAE</th>
                        <th>Bias</th>
                      </tr>
                    </thead>
                    <tbody>
                      {auditObj.top_error_lanes.length === 0 ? (
                        <tr><td colSpan={4} style={{ color: 'var(--muted)' }}>Not enough multi-load lanes to rank.</td></tr>
                      ) : (
                        auditObj.top_error_lanes.map((l) => (
                          <tr key={l.lane}>
                            <td>{l.lane}</td>
                            <td>{l.count}</td>
                            <td>${l.mae}</td>
                            <td>{l.bias >= 0 ? `+$${l.bias}` : `-$${Math.abs(l.bias)}`}</td>
                          </tr>
                        ))
                      )}
                    </tbody>
                  </table>
                </div>
              </div>
            </div>
          </div>
        )}
      </div>

      {/* Step 2 & Step 3: Expert Diagnosis + Custom Window + Supporting Docs + Retrain */}
      {currentAudit && (
        <div className="grid-2">
          <div className="card">
            <h3 className="card-title">
              <span style={{ display: 'inline-flex', alignItems: 'center', gap: 8 }}>
                <FileText size={18} /> Step 2: Domain Expert Diagnosis &amp; Documents
              </span>
              <a
                className="btn btn-secondary"
                href={`/api/cl/report/${currentAudit.audit_id}`}
                style={{ textDecoration: 'none', padding: '6px 10px', fontSize: 12 }}
              >
                <Download size={13} /> Download Report (.md)
              </a>
            </h3>

            <div className="form-grid">
              <div className="form-group">
                <label>Reviewer / Expert Name</label>
                <input value={expertName} onChange={(e) => setExpertName(e.target.value)} />
              </div>

              <div className="form-group">
                <label>Rolling Window Preset</label>
                <select
                  value={windowPreset}
                  onChange={(e) => {
                    const v = e.target.value
                    setWindowPreset(v)
                    if (v !== 'custom') setWindowMonths(Number(v))
                  }}
                >
                  <option value="6">6 Months</option>
                  <option value="10">10 Months (Drop oldest 2 mo when adding 2 mo)</option>
                  <option value="12">12 Months (Full Annual Seasonality)</option>
                  <option value="18">18 Months</option>
                  <option value="0">All History (Expanding Window)</option>
                  <option value="custom">Custom Exact Months...</option>
                </select>
              </div>

              {windowPreset === 'custom' && (
                <div className="form-group full">
                  <label>Exact Rolling Window Length (Months, 1–60)</label>
                  <input
                    type="number"
                    min="1"
                    max="60"
                    value={windowMonths}
                    onChange={(e) => setWindowMonths(Math.max(1, Math.min(60, Number(e.target.value) || 1)))}
                  />
                </div>
              )}
            </div>

            <div style={{ marginTop: 12 }}>
              <label style={{ fontSize: 12, fontWeight: 600, color: 'var(--muted)', display: 'block', marginBottom: 6 }}>
                Why did rates shift? (Select causes or add custom &quot;Other&quot; reason)
              </label>
              <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6 }}>
                {REASON_OPTIONS.map((tag) => {
                  const active = reasonTags.includes(tag)
                  return (
                    <button
                      key={tag}
                      type="button"
                      onClick={() => toggleTag(tag)}
                      className={`btn ${active ? 'btn-primary' : 'btn-secondary'}`}
                      style={{ padding: '6px 10px', fontSize: 12 }}
                    >
                      {tag}
                    </button>
                  )
                })}
                {customOnlyTags.map((tag) => (
                  <button
                    key={tag}
                    type="button"
                    onClick={() => toggleTag(tag)}
                    className="btn btn-primary"
                    style={{ padding: '6px 10px', fontSize: 12 }}
                    title="Click to remove"
                  >
                    {tag} ×
                  </button>
                ))}
              </div>
              <div style={{ display: 'flex', gap: 8, marginTop: 8 }}>
                <input
                  type="text"
                  value={customReason}
                  onChange={(e) => setCustomReason(e.target.value)}
                  onKeyDown={(e) => {
                    if (e.key === 'Enter') {
                      e.preventDefault()
                      addCustomReason()
                    }
                  }}
                  placeholder="Other reason (e.g., Port Strike, Tariff Change, New Customer RFP)"
                  style={{ flex: 1, padding: '7px 10px', borderRadius: 8, border: '1px solid var(--border)', fontSize: 13 }}
                />
                <button type="button" className="btn btn-secondary" onClick={addCustomReason} style={{ padding: '7px 12px', fontSize: 12.5 }}>
                  <Plus size={14} /> Add Reason
                </button>
              </div>
            </div>

            <div className="form-group" style={{ marginTop: 12 }}>
              <label>Expert Explanation &amp; Market Context</label>
              <textarea
                rows={3}
                value={expertNotes}
                onChange={(e) => setExpertNotes(e.target.value)}
                placeholder="Explain operational or market reasons behind observed drift..."
                style={{ padding: 10, borderRadius: 8, border: '1px solid var(--border)', fontFamily: 'inherit', fontSize: 13 }}
              />
            </div>

            <div style={{ marginTop: 12, padding: 10, borderRadius: 8, background: 'var(--surface-alt)', border: '1px solid var(--border)' }}>
              <label style={{ fontSize: 12, fontWeight: 600, color: 'var(--muted)', display: 'flex', alignItems: 'center', gap: 6, marginBottom: 6 }}>
                <Paperclip size={14} /> Attach Supporting Documents (PDF, DOCX, CSV, TXT, PNG)
              </label>
              <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap', alignItems: 'center' }}>
                <input
                  type="file"
                  multiple
                  accept=".pdf,.docx,.doc,.txt,.md,.csv,.png,.jpg,.json"
                  onChange={(e) => setDocFiles(Array.from(e.target.files || []))}
                  style={{ fontSize: 12.5 }}
                />
                <button
                  type="button"
                  className="btn btn-secondary"
                  disabled={docFiles.length === 0 || uploadingDocs}
                  onClick={uploadSupportingDocs}
                  style={{ padding: '6px 12px', fontSize: 12 }}
                >
                  {uploadingDocs ? 'Uploading...' : `Attach (${docFiles.length})`}
                </button>
              </div>
              {attachedDocs.length > 0 && (
                <div style={{ marginTop: 8, display: 'flex', gap: 6, flexWrap: 'wrap' }}>
                  {attachedDocs.map((d) => (
                    <a
                      key={d.filename}
                      href={`/api/cl/expert-docs/${currentAudit.audit_id}/${encodeURIComponent(d.filename)}`}
                      className="badge badge-success"
                      style={{ textDecoration: 'none' }}
                    >
                      {d.filename} ({Math.max(1, Math.round(d.size_bytes / 1024))} KB)
                    </a>
                  ))}
                </div>
              )}
            </div>

            <div style={{ marginTop: 12, display: 'flex', alignItems: 'center', gap: 10 }}>
              <button type="button" className="btn btn-secondary" onClick={saveExpertReport}>
                Save Expert Diagnosis
              </button>
              {expertSaved && (
                <span className="badge badge-success">
                  <CheckCircle2 size={13} /> Saved to SQLite
                </span>
              )}
            </div>
          </div>

          <div className="card">
            <h3 className="card-title">Step 3: Sliding-Window Merge, Retrain &amp; Promote</h3>

            {windowPreview && (
              <div className="alert alert-warn" style={{ background: '#f0f7f8', borderColor: '#bcd6dc', color: 'var(--text)' }}>
                <div style={{ fontWeight: 700, marginBottom: 4 }}>
                  Rolling Window Plan ({windowPreview.window_months === 0 ? 'All History' : `${windowPreview.window_months} Months`})
                </div>
                <div style={{ fontSize: 12.5 }}>
                  <strong>Keeping ({windowPreview.kept_months.length} mo):</strong> {windowPreview.kept_months.join(', ')} ({windowPreview.rows_kept.toLocaleString()} loads)
                </div>
                <div style={{ fontSize: 12.5, marginTop: 3 }}>
                  <strong>Trimming Old Months:</strong>{' '}
                  {windowPreview.dropped_months.length > 0
                    ? `${windowPreview.dropped_months.join(', ')} (${windowPreview.rows_dropped.toLocaleString()} rows removed)`
                    : 'None (all merged months fit inside window)'}
                </div>
              </div>
            )}

            <div className="form-grid">
              <div className="form-group">
                <label>Training Mode</label>
                <select value={mode} onChange={(e) => setMode(e.target.value)}>
                  <option value="eco">Eco — Render Free Safe (&lt;512 MiB, ~22s)</option>
                  <option value="fast">Fast Ensemble — Local/2GB+ (LGB + CAT + XGB, ~2m)</option>
                  <option value="full">Full 8-Model Ensemble — Local Recommended (~4.5m)</option>
                </select>
              </div>
              <div className="form-group" style={{ justifyContent: 'flex-end' }}>
                <label style={{ display: 'flex', alignItems: 'center', gap: 8, cursor: 'pointer', color: 'var(--text)' }}>
                  <input type="checkbox" checked={autoPromote} onChange={(e) => setAutoPromote(e.target.checked)} />
                  Auto-promote Challenger to Production
                </label>
                <label style={{ display: 'flex', alignItems: 'center', gap: 8, cursor: 'pointer', color: 'var(--text)', marginTop: 6 }}>
                  <input type="checkbox" checked={filterOutliers} onChange={(e) => setFilterOutliers(e.target.checked)} />
                  Filter target outliers (0.65x–1.65x)
                </label>
              </div>
            </div>

            <div style={{ marginTop: 10, fontSize: 12, color: 'var(--muted)', background: 'var(--surface-alt)', padding: '8px 10px', borderRadius: 8 }}>
              <strong>Deployment Tip:</strong> On Render Free (512 MiB ephemeral disk), use <code>Eco</code> for live demos or train <code>Full</code> locally, export/commit <code>ensemble_bundle.joblib</code>, and push to Git for permanent updates.
            </div>

            <div style={{ marginTop: 14 }}>
              <button
                type="button"
                className="btn btn-primary"
                onClick={startRetrain}
                disabled={job && (job.status === 'queued' || job.status === 'running')}
              >
                <Play size={15} />
                {job && (job.status === 'queued' || job.status === 'running')
                  ? 'Retraining Sliding Window...'
                  : 'Merge Window, Retrain & Evaluate'}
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

                {job.status === 'completed' && job.result && (
                  <div style={{ marginTop: 10, paddingTop: 10, borderTop: '1px solid var(--border)', fontSize: 13 }}>
                    <strong>Champion vs. Challenger (Latest Holdout):</strong>{' '}
                    Old RMSE <strong>${job.result.champion_metrics?.clean_rmse ?? '—'}</strong> → New RMSE{' '}
                    <strong style={{ color: 'var(--accent)' }}>
                      ${job.result.challenger_metadata?.holdout_metrics?.clean_rmse?.toFixed(2) ?? '—'}
                    </strong>{' '}
                    ({job.result.promoted ? 'Promoted Live' : 'Kept Champion'})
                  </div>
                )}
              </div>
            )}
          </div>
        </div>
      )}

      {/* Past Continuous Learning Audits */}
      <div className="card">
        <h3 className="card-title">Continuous Learning &amp; Drift Audit Log (SQLite)</h3>
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Audit ID</th>
                <th>File</th>
                <th>Rows</th>
                <th>Audit RMSE</th>
                <th>Bias</th>
                <th>Expert Tags</th>
                <th>Docs</th>
                <th>Retrained Run</th>
                <th>Report</th>
              </tr>
            </thead>
            <tbody>
              {(statusData?.audits || []).length === 0 ? (
                <tr>
                  <td colSpan={9} style={{ textAlign: 'center', color: 'var(--muted)', padding: 16 }}>
                    No drift audits recorded yet. Upload actuals or click &quot;Load Demo Actuals&quot; above.
                  </td>
                </tr>
              ) : (
                statusData.audits.map((a) => (
                  <tr key={a.audit_id}>
                    <td><code>{a.audit_id}</code></td>
                    <td>{a.filename}</td>
                    <td>{a.n_rows.toLocaleString()}</td>
                    <td>${a.clean_rmse?.toFixed(2)}</td>
                    <td>{a.clean_bias >= 0 ? `+$${a.clean_bias?.toFixed(2)}` : `-$${Math.abs(a.clean_bias)?.toFixed(2)}`}</td>
                    <td>{a.reason_tags?.length ? a.reason_tags.join(', ') : '—'}</td>
                    <td>{a.supporting_docs?.length || 0}</td>
                    <td>{a.retrain_run_id ? <code>{a.retrain_run_id}</code> : 'Pending'}</td>
                    <td>
                      <a href={`/api/cl/report/${a.audit_id}`} style={{ color: 'var(--primary)', fontWeight: 600 }}>
                        Download .md
                      </a>
                    </td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  )
}