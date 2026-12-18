import React, { useEffect, useState } from 'react'
import {
  Area,
  AreaChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { Calculator, Calendar, Trash2, Truck } from 'lucide-react'

export default function QuoteWorkbench({ meta }) {
  const cities = meta?.cities || []
  const [pickup, setPickup] = useState('Lexington')
  const [delivery, setDelivery] = useState('Fort Wayne')
  const [distance, setDistance] = useState('360')
  const [equipment, setEquipment] = useState('Dry Van')
  const [weight, setWeight] = useState('32000')
  const [date, setDate] = useState('2025-12-15')
  const [marketIndex, setMarketIndex] = useState('')

  const [prediction, setPrediction] = useState(null)
  const [forecast, setForecast] = useState(null)
  const [history, setHistory] = useState([])
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')

  const loadHistory = async () => {
    try {
      const res = await fetch('/api/predictions/history')
      if (res.ok) {
        const data = await res.json()
        setHistory(data.items || [])
      }
    } catch (_) {}
  }

  const runForecast = async (p = pickup, d = delivery, distVal = distance, eq = equipment, w = weight) => {
    try {
      const res = await fetch('/api/predict/range', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          pickup: p,
          delivery: d,
          distance: distVal ? Number(distVal) : null,
          equipment: eq,
          weight: Number(w) || 32000,
          start_date: '2025-12-01',
          end_date: '2025-12-31',
        }),
      })
      if (res.ok) {
        setForecast(await res.json())
      }
    } catch (_) {}
  }

  useEffect(() => {
    loadHistory()
    runForecast()
  }, [])

  const handlePredict = async (e) => {
    e.preventDefault()
    setLoading(true)
    setError('')
    try {
      const payload = {
        pickup,
        delivery,
        distance: distance ? Number(distance) : null,
        equipment,
        weight: Number(weight),
        date,
        market_index: marketIndex ? Number(marketIndex) : null,
      }
      const res = await fetch('/api/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      })
      const data = await res.json()
      if (!res.ok) throw new Error(data.detail || 'Prediction failed')
      setPrediction(data)
      if (!distance) setDistance(String(data.distance))
      await Promise.all([loadHistory(), runForecast(pickup, delivery, distance || data.distance, equipment, weight)])
    } catch (err) {
      setError(err.message)
    } finally {
      setLoading(false)
    }
  }

  const handleDeleteQuote = async (id) => {
    await fetch(`/api/predictions/history/${id}`, { method: 'DELETE' })
    loadHistory()
  }

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 18 }}>
      <div className="grid-asymmetric">
        <div className="card">
          <h3 className="card-title">
            <span style={{ display: 'inline-flex', alignItems: 'center', gap: 8 }}>
              <Calculator size={18} /> Live Load Rate Estimator
            </span>
            <span className="badge badge-info">{cities.length} Cities</span>
          </h3>

          {error && <div className="alert alert-error">{error}</div>}

          <form onSubmit={handlePredict} className="form-grid">
            <div className="form-group">
              <label>Origin (Pickup)</label>
              <select
                value={pickup}
                onChange={(e) => {
                  setPickup(e.target.value)
                  setDistance('')
                }}
              >
                {cities.map((c) => (
                  <option key={c.name} value={c.name}>
                    {c.name} {c.is_unseen_validation_city ? '(New Val City)' : ''}
                  </option>
                ))}
              </select>
            </div>

            <div className="form-group">
              <label>Destination (Delivery)</label>
              <select
                value={delivery}
                onChange={(e) => {
                  setDelivery(e.target.value)
                  setDistance('')
                }}
              >
                {cities.map((c) => (
                  <option key={c.name} value={c.name}>
                    {c.name} {c.is_unseen_validation_city ? '(New Val City)' : ''}
                  </option>
                ))}
              </select>
            </div>

            <div className="form-group">
              <label>Equipment Type</label>
              <select value={equipment} onChange={(e) => setEquipment(e.target.value)}>
                <option value="Dry Van">Dry Van</option>
                <option value="Flatbed">Flatbed</option>
                <option value="Reefer">Reefer</option>
              </select>
            </div>

            <div className="form-group">
              <label>Distance (mi, blank = auto)</label>
              <input
                type="number"
                step="0.1"
                placeholder="Auto from coords"
                value={distance}
                onChange={(e) => setDistance(e.target.value)}
              />
            </div>

            <div className="form-group">
              <label>Weight (lb)</label>
              <input
                type="number"
                step="100"
                value={weight}
                onChange={(e) => setWeight(e.target.value)}
              />
            </div>

            <div className="form-group">
              <label>Load Date</label>
              <input type="date" value={date} onChange={(e) => setDate(e.target.value)} />
            </div>

            <div className="form-group full">
              <label>Market Index Override (optional — auto uses daily market curve)</label>
              <input
                type="number"
                step="0.01"
                placeholder="Leave blank for daily market_index"
                value={marketIndex}
                onChange={(e) => setMarketIndex(e.target.value)}
              />
            </div>

            <div className="form-group full" style={{ marginTop: 4 }}>
              <button type="submit" className="btn btn-primary" disabled={loading}>
                <Truck size={16} />
                {loading ? 'Predicting...' : 'Predict Freight Rate'}
              </button>
            </div>
          </form>

          {prediction?.breakdown?.distance_warning && (
            <div className="alert alert-warn" style={{ marginTop: 12, marginBottom: 0 }}>
              <div>{prediction.breakdown.distance_warning}</div>
              <button
                type="button"
                className="btn btn-secondary"
                style={{ marginTop: 8, padding: '5px 10px', fontSize: 12 }}
                onClick={() => setDistance('')}
              >
                Clear to Auto Road Distance
              </button>
            </div>
          )}

          {Number(weight) < 0 && (
            <div className="alert alert-warn" style={{ marginTop: 12, marginBottom: 0 }}>
              Negative weight detected — pipeline automatically repairs sign-flip via <code>abs(weight)</code>.
            </div>
          )}
        </div>

        <div style={{ display: 'flex', flexDirection: 'column', gap: 18 }}>
          {prediction ? (
            <div className="card">
              <div className="hero-rate">
                <div>
                  <div style={{ fontSize: 12, opacity: 0.85, textTransform: 'uppercase', letterSpacing: '0.04em' }}>
                    Predicted Posted Rate ({pickup} → {delivery})
                  </div>
                  <div className="big">${prediction.predicted_rate.toLocaleString(undefined, { minimumFractionDigits: 2 })}</div>
                </div>
                <div style={{ textAlign: 'right' }}>
                  <div style={{ fontSize: 20, fontWeight: 700 }}>${prediction.rate_per_mile.toFixed(2)} / mi</div>
                  <div style={{ fontSize: 12, opacity: 0.85 }}>
                    {prediction.distance} mi • Market Index {prediction.effective_market_index}
                  </div>
                </div>
              </div>

              <div className="grid-4" style={{ marginBottom: 12 }}>
                {Object.entries(prediction.breakdown.per_model_rates).map(([m, val]) => (
                  <div key={m} className="stat-card" style={{ padding: '10px 12px' }}>
                    <div className="stat-label">{m.toUpperCase()}</div>
                    <div className="stat-value" style={{ fontSize: 18 }}>${val.toFixed(2)}</div>
                  </div>
                ))}
              </div>

              <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap', fontSize: 12.5, color: 'var(--muted)' }}>
                <span className="badge badge-info">
                  Temporal Basis: ${prediction.breakdown.temporal_component_rpm.toFixed(3)}/mi
                </span>
                <span className="badge badge-info">
                  Spatial/Load Residual: {prediction.breakdown.spatial_load_component_rpm >= 0 ? '+' : ''}
                  ${prediction.breakdown.spatial_load_component_rpm.toFixed(3)}/mi
                </span>
                <span className="badge badge-success">
                  Haversine: {prediction.breakdown.haversine_miles} mi (Circuity {prediction.breakdown.circuity_ratio}x)
                </span>
                {prediction.breakdown.unseen_city_involved && (
                  <span className="badge badge-warn">Zero-shot Unseen Validation City</span>
                )}
              </div>
            </div>
          ) : (
            <div className="card" style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
              <div>
                <h3 className="card-title" style={{ marginBottom: 4 }}>Ready for Live Inference</h3>
                <p style={{ margin: 0, fontSize: 13, color: 'var(--muted)' }}>
                  Submit any lane on the left to inspect per-model predictions (LightGBM, CatBoost, XGBoost, MLP) and save the quote to SQLite.
                </p>
              </div>
            </div>
          )}

          <div className="card">
            <h3 className="card-title">
              <span style={{ display: 'inline-flex', alignItems: 'center', gap: 8 }}>
                <Calendar size={18} /> December 2025 Lane Trajectory ({forecast?.lane || `${pickup} → ${delivery}`})
              </span>
              {forecast && (
                <span className="badge badge-success">
                  Min ${forecast.summary.min} • Mean ${forecast.summary.mean} • Max ${forecast.summary.max}
                </span>
              )}
            </h3>
            <div style={{ width: '100%', height: 240 }}>
              {forecast ? (
                <ResponsiveContainer>
                  <AreaChart data={forecast.series} margin={{ top: 8, right: 16, left: 4, bottom: 0 }}>
                    <defs>
                      <linearGradient id="rateFill" x1="0" y1="0" x2="0" y2="1">
                        <stop offset="5%" stopColor="#064A56" stopOpacity={0.28} />
                        <stop offset="95%" stopColor="#064A56" stopOpacity={0.02} />
                      </linearGradient>
                    </defs>
                    <CartesianGrid strokeDasharray="3 3" stroke="#e2eaec" />
                    <XAxis dataKey="date" tickFormatter={(v) => v.slice(5)} tick={{ fontSize: 11 }} />
                    <YAxis domain={['auto', 'auto']} tickFormatter={(v) => `$${v}`} tick={{ fontSize: 11 }} width={58} />
                    <Tooltip
                      formatter={(val, name) => [name === 'predicted_rate' ? `$${val}` : val, name === 'predicted_rate' ? 'Predicted Rate' : name]}
                      labelFormatter={(lbl, payload) => `${lbl} (${payload?.[0]?.payload?.dow || ''})`}
                    />
                    <Area type="monotone" dataKey="predicted_rate" stroke="#064A56" strokeWidth={2.4} fill="url(#rateFill)" />
                  </AreaChart>
                </ResponsiveContainer>
              ) : (
                <div style={{ padding: 40, textAlign: 'center', color: 'var(--muted)' }}>Loading December forecast...</div>
              )}
            </div>
          </div>
        </div>
      </div>

      <div className="card">
        <h3 className="card-title">
          <span>Saved Quote History (SQLite Persistence)</span>
          <span className="badge badge-info">{history.length} recent quotes</span>
        </h3>
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Date</th>
                <th>Lane</th>
                <th>Equipment</th>
                <th>Distance</th>
                <th>Weight</th>
                <th>Market Index</th>
                <th>Rate / Mile</th>
                <th>Predicted Rate</th>
                <th></th>
              </tr>
            </thead>
            <tbody>
              {history.length === 0 ? (
                <tr>
                  <td colSpan={9} style={{ textAlign: 'center', color: 'var(--muted)', padding: 18 }}>
                    No quotes logged yet. Click &quot;Predict Freight Rate&quot; above to save one.
                  </td>
                </tr>
              ) : (
                history.map((h) => (
                  <tr key={h.id}>
                    <td>{h.load_date}</td>
                    <td>{h.pickup} → {h.delivery}</td>
                    <td>{h.equipment}</td>
                    <td>{h.distance} mi</td>
                    <td>{Number(h.weight).toLocaleString()} lb</td>
                    <td>{h.market_index.toFixed(3)}</td>
                    <td>${h.rate_per_mile.toFixed(2)}</td>
                    <td style={{ fontWeight: 700, color: 'var(--primary)' }}>${h.predicted_rate.toFixed(2)}</td>
                    <td>
                      <button
                        type="button"
                        className="btn btn-secondary"
                        style={{ padding: '4px 8px' }}
                        onClick={() => handleDeleteQuote(h.id)}
                        title="Delete quote"
                      >
                        <Trash2 size={13} />
                      </button>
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
