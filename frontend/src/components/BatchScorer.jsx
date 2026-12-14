import React, { useState } from 'react'
import { CheckCircle2, Download, FileSpreadsheet, Play } from 'lucide-react'

export default function BatchScorer() {
  const [file, setFile] = useState(null)
  const [uploading, setUploading] = useState(false)
  const [scoring, setScoring] = useState(false)
  const [scoreResult, setScoreResult] = useState(null)
  const [error, setError] = useState('')

  const handleUploadPredict = async (e) => {
    e.preventDefault()
    if (!file) return
    setUploading(true)
    setError('')
    try {
      const form = new FormData()
      form.append('file', file)
      const res = await fetch('/api/predict/batch', { method: 'POST', body: form })
      if (!res.ok) {
        const err = await res.json()
        throw new Error(err.detail || 'Batch prediction failed')
      }
      const blob = await res.blob()
      const url = URL.createObjectURL(blob)
      const a = document.createElement('a')
      a.href = url
      a.download = `predicted_${file.name}`
      a.click()
      URL.revokeObjectURL(url)
    } catch (err) {
      setError(err.message)
    } finally {
      setUploading(false)
    }
  }

  const handleRunScorer = async () => {
    setScoring(true)
    setError('')
    try {
      const res = await fetch('/api/predict/score-validation', { method: 'POST' })
      const data = await res.json()
      if (!res.ok) throw new Error(data.detail || 'Scorer failed')
      setScoreResult(data)
    } catch (err) {
      setError(err.message)
    } finally {
      setScoring(false)
    }
  }

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 18 }}>
      {error && <div className="alert alert-error">{error}</div>}

      <div className="grid-2">
        <div className="card">
          <h3 className="card-title">
            <span style={{ display: 'inline-flex', alignItems: 'center', gap: 8 }}>
              <FileSpreadsheet size={18} /> Batch CSV Inference
            </span>
          </h3>
          <p style={{ fontSize: 13, color: 'var(--muted)', marginTop: 0 }}>
            Upload any CSV with <code>pickup, delivery, equipment, weight, date</code> (and optional{' '}
            <code>distance, market_index</code>). Negative weights and missing fields are cleaned automatically before inference.
          </p>
          <form onSubmit={handleUploadPredict} style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
            <input
              type="file"
              accept=".csv"
              onChange={(e) => setFile(e.target.files?.[0] || null)}
              style={{ padding: 10, border: '1px dashed var(--border)', borderRadius: 8, background: 'var(--surface-alt)' }}
            />
            <button type="submit" className="btn btn-primary" disabled={!file || uploading}>
              <Download size={16} />
              {uploading ? 'Scoring CSV...' : 'Run Batch Prediction & Download CSV'}
            </button>
          </form>
        </div>

        <div className="card">
          <h3 className="card-title">
            <span style={{ display: 'inline-flex', alignItems: 'center', gap: 8 }}>
              <CheckCircle2 size={18} /> Official Assessment Scorer (score.py)
            </span>
          </h3>
          <p style={{ fontSize: 13, color: 'var(--muted)', marginTop: 0 }}>
            Generate fresh predictions for all <strong>12,000</strong> rows in <code>data/validation.csv</code> and all{' '}
            <strong>31</strong> days in <code>data/december_chart_inputs.csv</code> using the currently deployed model bundle,
            then validate with <code>score.py</code>.
          </p>
          <button type="button" className="btn btn-primary" onClick={handleRunScorer} disabled={scoring}>
            <Play size={16} />
            {scoring ? 'Scoring 12,031 Loads & Running score.py...' : 'Generate Validation Outputs & Run score.py'}
          </button>

          {scoreResult && (
            <div className="alert alert-success" style={{ marginTop: 14, marginBottom: 0 }}>
              {scoreResult.scorer_output.map((line, i) => (
                <div key={i}>{line}</div>
              ))}
              <div style={{ marginTop: 6, fontSize: 12 }}>
                Validation Mean: <strong>${scoreResult.validation_stats.mean}</strong> • December Mean:{' '}
                <strong>${scoreResult.december_stats.mean}</strong>
              </div>
            </div>
          )}
        </div>
      </div>

      <div className="card">
        <h3 className="card-title">Generated December 2025 Scorer Chart (candidate_december.png)</h3>
        <img
          src={scoreResult?.chart_url || '/scorer_results/candidate_december.png'}
          alt="Candidate December 2025 Predicted Load Rate"
          style={{ width: '100%', maxWidth: 920, borderRadius: 8, border: '1px solid var(--border)' }}
        />
      </div>
    </div>
  )
}
