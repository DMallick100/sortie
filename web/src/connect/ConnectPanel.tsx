import type { Mission } from '../domain/mission'
import type { FrameMessage } from '../sim/messages'
import { describeReplan, formatXmlForDisplay } from './preview'
import { describeCotOutput } from './status'
import type { Connect } from './useConnect'

interface ConnectPanelProps {
  readonly mission: Mission
  readonly selectedAssetId: string | null
  readonly frame: FrameMessage | null
  readonly connect: Connect
  readonly taskMode: boolean
  readonly onTaskModeChange: (on: boolean) => void
}

/** Cursor-on-Target: where positions go, what Sortie sends, and a simulated incoming task. */
export function ConnectPanel(props: ConnectPanelProps) {
  const { mission, selectedAssetId, frame, connect, taskMode } = props
  const status = connect.status
  const route = mission.routes.find((r) => r.assetId === selectedAssetId)
  const canPreview = route !== undefined && route.waypoints.length > 0 && !connect.busy
  const canTask = route !== undefined && route.waypoints.length >= 2 && !connect.busy
  const result = connect.taskResult

  return (
    <section className="connect" aria-label="Connect" aria-busy={connect.busy}>
      <h2>Connect (Cursor-on-Target)</h2>
      <p className="hint" aria-live="polite">
        CoT output: <strong>{status ? describeCotOutput(status) : '…'}</strong>
        {status?.enabled && ` · ${status.sentCount} sent`}
        {status && !status.enabled && !status.configError && ' (set SORTIE_COT_URL to send)'}
      </p>
      {status?.configError && <p className="error">{status.configError}</p>}
      {status?.lastError && <p className="error">Last send failed: {status.lastError}</p>}
      <div className="row">
        <button
          className="button grow"
          disabled={!canPreview}
          onClick={() => selectedAssetId && connect.preview(mission, selectedAssetId, frame)}
        >
          Preview CoT{selectedAssetId ? ` for ${selectedAssetId}` : ''}
        </button>
        <button className="button secondary" onClick={connect.refreshStatus}>
          Refresh
        </button>
      </div>
      {connect.previewXml && <pre className="cot-xml" aria-label="CoT preview">{formatXmlForDisplay(connect.previewXml)}</pre>}
      <button
        className={taskMode ? 'button task-mode' : 'button'}
        disabled={!canTask}
        aria-pressed={taskMode}
        onClick={() => props.onTaskModeChange(!taskMode)}
      >
        {taskMode ? 'Click the map to place the point… (cancel)' : 'Simulate incoming task'}
      </button>
      {taskMode && (
        <p className="hint">
          Click a point of interest: the browser sends {selectedAssetId} a CoT investigate task.
        </p>
      )}
      {result?.kind === 'task' && result.replan && (
        <p className={result.replan.feasible ? 'all-clear' : 'error'}>{describeReplan(result.replan)}</p>
      )}
      {result?.kind === 'task' && result.replan?.feasible && (
        <p className="hint">The plan is updated; rehearse again to fly it.</p>
      )}
      {connect.sentTaskXml && (
        <details>
          <summary className="hint">CoT task sent</summary>
          <pre className="cot-xml">{formatXmlForDisplay(connect.sentTaskXml)}</pre>
        </details>
      )}
    </section>
  )
}
