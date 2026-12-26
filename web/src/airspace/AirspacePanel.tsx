import { useState } from 'react'
import type { Mission } from '../domain/mission'
import { flyableMission, rehearseBlocker } from '../sim/flyable'
import { ConflictList } from './ConflictList'
import type { DrawnAircraft } from './drawn'
import { sourceSummary } from './format'
import type { Resolution } from './report'
import { TrafficStatus } from './TrafficStatus'
import type { Deconflict, DeconflictState } from './useDeconflict'
import type { TrafficState } from './useTraffic'
import type { TrafficView } from './viewport'

const DEFAULT_GROUND_ELEVATION_M = 0

interface AirspacePanelProps {
  readonly mission: Mission
  readonly showTraffic: boolean
  readonly onShowTrafficChange: (show: boolean) => void
  /** Also draw aircraft parked or taxiing (onGround). Off by default. */
  readonly showOnGround: boolean
  readonly onShowOnGroundChange: (show: boolean) => void
  readonly traffic: TrafficState
  /** What the camera shows, and whether that's small enough to fetch. */
  readonly trafficView: TrafficView
  /** The aircraft drawn on the map (in view, capped). */
  readonly drawn: DrawnAircraft
  readonly deconflict: Deconflict
  /** `deconflict` narrowed to the current mission (see deconflictFor). */
  readonly current: DeconflictState
  readonly onApplyFix: (resolution: Resolution) => void
}

/**
 * Live traffic toggle (traffic follows the camera), "Check conflicts" (always uses the mission's
 * own area), and the conflict list with one-click fixes.
 */
export function AirspacePanel(props: AirspacePanelProps) {
  const { mission, showTraffic, traffic, deconflict, current } = props
  const [groundElevationM, setGroundElevationM] = useState(DEFAULT_GROUND_ELEVATION_M)
  const blocker = rehearseBlocker(mission)
  const isRunning = current.status === 'running'
  const checkedTraffic = current.report?.traffic

  return (
    <section className="airspace" aria-label="Airspace" aria-busy={isRunning}>
      <h2>Airspace</h2>
      <label className="hint row">
        <input
          type="checkbox"
          checked={showTraffic}
          onChange={(e) => props.onShowTrafficChange(e.target.checked)}
        />
        Show live traffic
      </label>
      {showTraffic && (
        <label className="hint row">
          <input
            type="checkbox"
            checked={props.showOnGround}
            onChange={(e) => props.onShowOnGroundChange(e.target.checked)}
          />
          Show aircraft on the ground
        </label>
      )}
      {showTraffic && <TrafficStatus traffic={traffic} view={props.trafficView} drawn={props.drawn} />}
      <label className="hint row">
        Ground elevation (m above sea level)
        <input
          className="number"
          type="number"
          min={-500}
          max={6000}
          value={groundElevationM}
          onChange={(e) => setGroundElevationM(Number(e.target.value) || 0)}
        />
      </label>
      <button
        className="button"
        disabled={blocker !== null || isRunning}
        title={blocker ?? undefined}
        onClick={() => deconflict.run(mission, flyableMission(mission), groundElevationM)}
      >
        {isRunning ? 'Checking…' : 'Check conflicts'}
      </button>
      {current.report && checkedTraffic && (
        <p className="hint">
          Checked against {checkedTraffic.aircraftCount} aircraft ({sourceSummary(checkedTraffic)}),
          launching now.
        </p>
      )}
      {current.report && <ConflictList report={current.report} onApplyFix={props.onApplyFix} />}
    </section>
  )
}
