import { closestApproach, conflictTitle, conflictWindow, predictionNote } from './format'
import { fixesFor, type DeconflictReport, type Resolution } from './report'

interface ConflictListProps {
  readonly report: DeconflictReport
  readonly onApplyFix: (resolution: Resolution) => void
}

/** Each conflict with when, how close, and "Apply" buttons for the server-verified fixes. */
export function ConflictList({ report, onApplyFix }: ConflictListProps) {
  if (report.conflicts.length === 0) {
    return <p className="all-clear" role="status">No conflicts: every drone keeps its separation.</p>
  }
  return (
    <ul className="conflicts" aria-label="Conflicts">
      {report.conflicts.map((conflict) => (
        <li key={conflict.id} className={`conflict conflict-${conflict.kind}`}>
          <strong>{conflictTitle(conflict)}</strong>
          <span className="hint">{conflictWindow(conflict)} · {closestApproach(conflict)}</span>
          {predictionNote(conflict) && <span className="hint">{predictionNote(conflict)}</span>}
          <Fixes options={fixesFor(report, conflict)} onApplyFix={onApplyFix} />
        </li>
      ))}
      {report.unresolved.length > 0 && (
        <li className="hint">No verified fix found for {report.unresolved.join(', ')}.</li>
      )}
    </ul>
  )
}

function Fixes({ options, onApplyFix }: { readonly options: readonly Resolution[]; readonly onApplyFix: (r: Resolution) => void }) {
  if (options.length === 0) return null
  return (
    <div className="fixes">
      {options.map((option) => (
        <button
          key={option.description}
          className="button fix"
          title="Replace this drone's route with the verified fix"
          onClick={() => onApplyFix(option)}
        >
          Apply: {option.description}
        </button>
      ))}
    </div>
  )
}
