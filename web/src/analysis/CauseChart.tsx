import { causeBars, droneRuns } from './format'

const PERCENT = 100
import type { BatchReport } from './report'

interface CauseChartProps {
  readonly report: BatchReport
}

/**
 * Horizontal bars, one per failure cause, value labelled at the tip. The bars are decoration;
 * the list text ("Lost (attrition): 11") carries the data for screen readers.
 */
export function CauseChart({ report }: CauseChartProps) {
  const total = droneRuns(report)
  return (
    <figure className="cause-chart">
      <figcaption className="hint">Failures by cause (of {total} drone-runs)</figcaption>
      <ul>
        {causeBars(report).map((bar) => (
          <li key={bar.cause} title={`${bar.label}: ${bar.count} of ${total} drone-runs`}>
            <span className="cause-label">{bar.label}</span>
            <span className="cause-track" aria-hidden="true">
              <span
                className={`cause-bar cause-${bar.cause}`}
                style={{ width: `${bar.widthFrac * PERCENT}%` }}
              />
            </span>
            <span className="cause-value">
              <span className="visually-hidden">: </span>
              {bar.count}
            </span>
          </li>
        ))}
      </ul>
    </figure>
  )
}
