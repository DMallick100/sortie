import { useState } from 'react'
import type { Mission } from '../domain/mission'
import { flyableMission, rehearseBlocker } from '../sim/flyable'
import { formatClock } from '../sim/format'
import { CauseChart } from './CauseChart'
import { formatInterval, formatRate, formatSuccess, PRESET_LABELS } from './format'
import { PRESETS, type Preset } from './report'
import { DEFAULT_RUNS, type Analysis, type AnalysisState } from './useAnalysis'

const RUNTIME_DECIMALS = 1

interface AnalysisPanelProps {
  readonly mission: Mission
  readonly analysis: Analysis
  /** `analysis` narrowed to the current mission (see analysisFor). */
  readonly current: AnalysisState
}

/** Preset picker, "Run 100 rehearsals", and the success-rate report. */
export function AnalysisPanel({ mission, analysis, current }: AnalysisPanelProps) {
  const [preset, setPreset] = useState<Preset>('contested')
  const blocker = rehearseBlocker(mission)
  const isRunning = current.status === 'running'
  const { report } = current

  return (
    <section className="analysis" aria-label="Analyze" aria-busy={isRunning}>
      <h2>Analyze</h2>
      <label className="hint row">
        Conditions
        <select value={preset} onChange={(e) => setPreset(e.target.value as Preset)}>
          {PRESETS.map((p) => (
            <option key={p} value={p}>{PRESET_LABELS[p]}</option>
          ))}
        </select>
      </label>
      <button
        className="button"
        disabled={blocker !== null || isRunning}
        title={blocker ?? undefined}
        onClick={() => analysis.run(mission, flyableMission(mission), preset)}
      >
        {isRunning ? 'Running…' : `Run ${DEFAULT_RUNS} rehearsals`}
      </button>
      {report && (
        <div className="report" aria-live="polite">
          <p className="success-rate">
            {formatSuccess(report)}
            <span className="hint"> success</span>
          </p>
          <p className="hint">
            {formatInterval(report)} · {PRESET_LABELS[report.preset]}
          </p>
          <p className="hint">Success: every drone completes its route and none enters a keep-out zone.</p>
          <CauseChart report={report} />
          <ul className="drone-rates">
            {report.perDrone.map((d) => (
              <li key={d.assetId}>
                {d.assetId} completed {formatRate(d.completionRate)} of runs
              </li>
            ))}
          </ul>
          <p className="hint">
            Mean mission time {formatClock(report.meanFlightTimeSec)} · computed in{' '}
            {report.runtimeSec.toFixed(RUNTIME_DECIMALS)} s
          </p>
        </div>
      )}
    </section>
  )
}
