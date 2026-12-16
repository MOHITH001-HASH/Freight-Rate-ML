import React, { useEffect, useState } from 'react'
import { BarChart3, Calculator, Cpu, FileSpreadsheet, RefreshCw, Truck } from 'lucide-react'
import QuoteWorkbench from './components/QuoteWorkbench.jsx'
import TrainingLab from './components/TrainingLab.jsx'
import ContinuousLearning from './components/ContinuousLearning.jsx'
import DataQualityExplorer from './components/DataQualityExplorer.jsx'
import BatchScorer from './components/BatchScorer.jsx'

const TABS = [
  { id: 'quote', label: 'Rate Estimator', icon: Calculator },
  { id: 'cl', label: 'Continuous Learning', icon: RefreshCw },
  { id: 'train', label: 'Model Training Lab', icon: Cpu },
  { id: 'eda', label: 'EDA & Validation', icon: BarChart3 },
  { id: 'batch', label: 'Batch & Scorer', icon: FileSpreadsheet },
]

export default function App() {
  const [activeTab, setActiveTab] = useState('quote')
  const [health, setHealth] = useState(null)
  const [meta, setMeta] = useState(null)

  const refreshMeta = async () => {
    try {
      const hRes = await fetch('/api/health')
      if (hRes.ok) {
        const h = await hRes.json()
        setHealth(h)
        if (h.model_loaded) {
          const mRes = await fetch('/api/metadata')
          if (mRes.ok) setMeta(await mRes.json())
        }
      }
    } catch (_) {}
  }

  useEffect(() => {
    refreshMeta()
  }, [])

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand">
          <div className="brand-icon">
            <Truck size={20} />
          </div>
          <div>
            <h1>Spotter Freight Rate Intelligence</h1>
            <p>Self-Updating ML Platform • Temporal-Harmonic Decomposition + Ensemble</p>
          </div>
        </div>
        <div className="status-pill">
          <span className={`dot ${health?.model_loaded ? '' : 'warn'}`} />
          {health?.model_loaded
            ? `Active: ${health.active_run.run_id} (${health.active_run.mode.toUpperCase()})`
            : 'No Model Bundle Loaded — Open Training Lab'}
        </div>
      </header>

      <nav className="nav-bar">
        {TABS.map((tab) => {
          const Icon = tab.icon
          return (
            <button
              key={tab.id}
              type="button"
              className={`nav-tab ${activeTab === tab.id ? 'active' : ''}`}
              onClick={() => setActiveTab(tab.id)}
            >
              <Icon size={16} />
              {tab.label}
            </button>
          )
        })}
      </nav>

      <main className="main-content">
        {activeTab === 'quote' && <QuoteWorkbench meta={meta} />}
        {activeTab === 'cl' && <ContinuousLearning onModelUpdated={refreshMeta} />}
        {activeTab === 'train' && <TrainingLab meta={meta} onModelUpdated={refreshMeta} />}
        {activeTab === 'eda' && <DataQualityExplorer />}
        {activeTab === 'batch' && <BatchScorer />}
      </main>
    </div>
  )
}