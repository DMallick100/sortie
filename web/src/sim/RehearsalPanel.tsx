import type { Mission } from '../domain/mission'
import { flyableMission, rehearseBlocker } from './flyable'
import { formatBattery, formatClock, STATUS_LABELS } from './format'
import type { Rehearsal } from './useRehearsal'

const SPEED_OPTIONS = [1, 10, 50] as const

interface RehearsalPanelProps {
  readonly mission: Mission
  readonly rehearsal: Rehearsal
  readonly speed: number
  readonly onSpeedChange: (speed: number) => void
}

/** Rehearse button, play/pause/stop, speed, sim clock, and per-drone status. */
export function RehearsalPanel({ mission, rehearsal, speed, onSpeedChange }: RehearsalPanelProps) {
  const blocker = rehearseBlocker(mission)
  const isActive = rehearsal.status === 'running' || rehearsal.status === 'paused'
  const isPaused = rehearsal.status === 'paused'
  const { frame } = rehearsal

  return (
    <section className="rehearsal" aria-label="Rehearsal">
      <div className="row">
        <button
          className="button grow"
          disabled={blocker !== null}
          title={blocker ?? undefined}
          onClick={() => rehearsal.start(flyableMission(mission), speed)}
        >
          {isActive ? 'Restart' : 'Rehearse'}
        </button>
        {isActive && (
          <button className="button" onClick={isPaused ? rehearsal.resume : rehearsal.pause}>
            {isPaused ? 'Play' : 'Pause'}
          </button>
        )}
        {isActive && <button className="button secondary" onClick={rehearsal.stop}>Stop</button>}
      </div>
      {blocker && <p className="hint">{blocker}</p>}
      <label className="hint row">
        Speed
        <select value={speed} onChange={(e) => onSpeedChange(Number(e.target.value))}>
          {SPEED_OPTIONS.map((s) => (
            <option key={s} value={s}>{s}×</option>
          ))}
        </select>
      </label>
      {frame && (
        <p className="clock">
          {formatClock(frame.tSec)}
          {rehearsal.status === 'done' && ' · done'}
          {isPaused && ' · paused'}
        </p>
      )}
      {frame && (
        <ul className="drones">
          {frame.vehicles.map((v) => (
            <li key={v.assetId}>
              <span className={`dot status-${v.status}`} aria-hidden="true" />
              {v.assetId} · {STATUS_LABELS[v.status]} · {formatBattery(v.batteryFrac)}
            </li>
          ))}
        </ul>
      )}
    </section>
  )
}
