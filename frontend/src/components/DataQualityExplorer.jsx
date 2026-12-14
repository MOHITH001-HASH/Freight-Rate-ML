import React, { useEffect, useState } from 'react'
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { AlertTriangle, Database } from 'lucide-react'

export default function DataQualityExplorer() {
  const [eda, setEda] = useState(null)
  const [loading, setLoading] = useState(true)

  useEffect(() => {
    fetch('/api/eda/summary')
      .then((r) => r.json())
      .then((d) => setEda(d))
      .finally(() => setLoading(false))
  }, [])

  if (loading) return <div className="card">Computing live dataset diagnostics...</div>
  if (!eda) return <div className="card">Could not load EDA summary.</div>

  const dq = eda.data_quality
  const tf = eda.cv_metrics?.temporal_folds || {}
  const uc = eda.cv_metrics?.unseen_city_validation || {}

  const modelRows = [
    ['baseline_notime_lgb', 'Baseline LGBM (Raw, No Time Decomp.)'],
    ['mlp', 'Hybrid Ridge + MLP'],
    ['xgb', 'Hybrid Ridge + XGBoost'],
    ['lgb', 'Hybrid Ridge + LightGBM'],
    ['cat', 'Hybrid Ridge + CatBoost'],
    ['ensemble', 'Hybrid Ensemble (35/35/20/10)'],
  ].filter(([k]) => tf[k])

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 18 }}>
      <div className="grid-4">
        <div className="stat-card">
          <div className="stat-label">Dataset Split</div>
          <div className="stat-value">48k / 12k</div>
          <div className="stat-sub">Jan–Oct train • Nov–Dec val</div>
        </div>
        <div className="stat-card">
          <div className="stat-label">Negative Weights Fixed</div>
          <div className="stat-value">{dq.train_negative_weights + dq.val_negative_weights}</div>
          <div className="stat-sub">{dq.train_negative_weights} train • {dq.val_negative_weights} val</div>
        </div>
        <div className="stat-card">
          <div className="stat-label">Target Outliers Filtered</div>
          <div className="stat-value">{dq.train_outliers}</div>
          <div className="stat-sub">{dq.train_outlier_pct}% outside 0.65x–1.65x</div>
        </div>
        <div className="stat-card">
          <div className="stat-label">Unseen Val Cities</div>
          <div className="stat-value">{dq.unseen_val_cities.length} / {dq.val_cities}</div>
          <div className="stat-sub">Zero-shot geo generalization</div>
        </div>
      </div>

      <div className="alert alert-warn" style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
        <AlertTriangle size={18} />
        <span>
          <strong>Regime-Switching Leakage Trap Discovered:</strong> <code>quote_signal</code> correlates at{' '}
          <strong>+0.996</strong> (Jan/Feb/Mar/Jun/Sep) and <strong>-0.993</strong> (Apr/May/Jul/Oct), then turns into
          pure noise in August and across all of <code>validation.csv</code>. Unseen validation cities:{' '}
          <code>{dq.unseen_val_cities.join(', ')}</code>.
        </span>
      </div>

      <div className="grid-2">
        <div className="card">
          <h3 className="card-title">
            <span style={{ display: 'inline-flex', alignItems: 'center', gap: 8 }}>
              <Database size={17} /> Monthly Correlation Trap: quote_signal vs. Rate/Mile
            </span>
          </h3>
          <div style={{ width: '100%', height: 250 }}>
            <ResponsiveContainer>
              <BarChart data={eda.monthly_quote_signal} margin={{ top: 8, right: 12, left: 0, bottom: 16 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2eaec" />
                <XAxis dataKey="month" tick={{ fontSize: 11 }} angle={-30} textAnchor="end" height={45} />
                <YAxis domain={[-1.05, 1.05]} tick={{ fontSize: 11 }} />
                <Tooltip />
                <Bar dataKey="corr_qs_rpm" name="Pearson r">
                  {eda.monthly_quote_signal.map((row) => (
                    <Cell
                      key={row.month}
                      fill={row.corr_qs_rpm > 0.5 ? '#0B6E4F' : row.corr_qs_rpm < -0.5 ? '#C0392B' : '#64748B'}
                    />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="card">
          <h3 className="card-title">Daily Clean Rate/Mile Trend (Jan–Oct 2025)</h3>
          <div style={{ width: '100%', height: 250 }}>
            <ResponsiveContainer>
              <LineChart data={eda.daily_series} margin={{ top: 8, right: 12, left: 0, bottom: 16 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2eaec" />
                <XAxis dataKey="date" tickFormatter={(v) => v.slice(5)} tick={{ fontSize: 11 }} minTickGap={22} />
                <YAxis domain={[1.95, 2.45]} tickFormatter={(v) => `$${v}`} tick={{ fontSize: 11 }} width={48} />
                <Tooltip />
                <Line type="monotone" dataKey="mean_rpm" name="Mean $/mi" stroke="#064A56" strokeWidth={2} dot={false} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {modelRows.length > 0 && (
        <div className="card">
          <h3 className="card-title">Expanding-Window Temporal CV & Unseen-City Benchmark</h3>
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Model Family</th>
                  <th>Fold 1 (Jul–Aug) Clean RMSE</th>
                  <th>Fold 2 (Aug–Sep) Clean RMSE</th>
                  <th>Fold 3 (Sep–Oct) Clean RMSE</th>
                  <th>Fold 3 Clean MAE</th>
                  <th>Fold 3 Clean R²</th>
                  <th>8-City Unseen RMSE</th>
                </tr>
              </thead>
              <tbody>
                {modelRows.map(([k, label]) => (
                  <tr key={k} style={k === 'ensemble' ? { background: '#f0f7f8', fontWeight: 700 } : undefined}>
                    <td>{label}</td>
                    <td>${tf[k][0].clean.rmse.toFixed(2)}</td>
                    <td>${tf[k][1].clean.rmse.toFixed(2)}</td>
                    <td>${tf[k][2].clean.rmse.toFixed(2)}</td>
                    <td>${tf[k][2].clean.mae.toFixed(2)}</td>
                    <td>{tf[k][2].clean.r2.toFixed(5)}</td>
                    <td>{uc[k] ? `$${uc[k].clean.rmse.toFixed(2)}` : '—'}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  )
}
