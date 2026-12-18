import type { DrawnAircraft } from './drawn'
import { creditSummary, drawnSummary, sourceSummary, viewCostNote } from './format'
import type { TrafficState } from './useTraffic'
import { MAX_FETCH_AREA_SQ_DEG, pollIntervalMs, type TrafficView } from './viewport'

export const NO_GROUND_MESSAGE = 'Tilt the camera toward the ground to see live traffic.'
export const ZOOM_IN_MESSAGE = 'Zoom in to see live traffic'

interface TrafficStatusProps {
  readonly traffic: TrafficState
  readonly view: TrafficView
  readonly drawn: DrawnAircraft
}

/** Live/recorded badge, update time, aircraft count, credits, or why nothing is shown. */
export function TrafficStatus({ traffic, view, drawn }: TrafficStatusProps) {
  if (view.kind === 'no-view') return <p className="hint" aria-live="polite">{NO_GROUND_MESSAGE}</p>
  if (view.kind === 'too-wide') {
    return (
      <p className="hint" aria-live="polite">
        {ZOOM_IN_MESSAGE}: this view is about {Math.round(view.areaSqDeg)} sq° and the limit is{' '}
        {MAX_FETCH_AREA_SQ_DEG} sq° (bigger boxes cost the most OpenSky credits).
      </p>
    )
  }
  const { snapshot } = traffic
  if (!snapshot) return traffic.error ? null : <p className="hint">Loading traffic…</p>
  return (
    <>
      <p className="hint" aria-live="polite">
        <span className={`badge badge-${snapshot.source}`}>{snapshot.source}</span> {drawnSummary(drawn)} ·{' '}
        {sourceSummary(snapshot)}
      </p>
      {snapshot.notice && <p className="hint">{snapshot.notice}</p>}
      <p className="hint">
        {creditSummary(snapshot.credits)}. {viewCostNote(view.credits, pollIntervalMs(view.credits))}
      </p>
    </>
  )
}
