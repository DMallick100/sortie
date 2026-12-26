import { useMemo, useState, type ChangeEvent, type DragEvent } from 'react'
import { AirspacePanel } from './airspace/AirspacePanel'
import { aircraftToDraw } from './airspace/drawn'
import type { Conflict, Resolution } from './airspace/report'
import { deconflictFor, useDeconflict } from './airspace/useDeconflict'
import { useTraffic } from './airspace/useTraffic'
import { trafficViewFor, type ViewRect } from './airspace/viewport'
import { AnalysisPanel } from './analysis/AnalysisPanel'
import { ConnectPanel } from './connect/ConnectPanel'
import { useConnect } from './connect/useConnect'
import type { FailurePoint } from './analysis/report'
import { analysisFor, useAnalysis } from './analysis/useAnalysis'
import { MissionMap } from './map/MissionMap'
import { addRoute, appendWaypoint, DEFAULT_NEW_WAYPOINT_ALT_M, removeWaypoint, replaceRoute } from './domain/editing'
import type { Mission, Route } from './domain/mission'
import { DEFAULT_CRUISE_SPEED_MPS } from './import/kml'
import { readMissionFile } from './import/readMissionFile'
import { flyableMission } from './sim/flyable'
import { RehearsalPanel } from './sim/RehearsalPanel'
import { useRehearsal } from './sim/useRehearsal'
import './App.css'

const EMPTY_MISSION: Mission = { name: 'Untitled mission', routes: [], keepOutZones: [] }
const DEFAULT_SPEED = 10
const NO_FAILURE_POINTS: readonly FailurePoint[] = []
const NO_CONFLICTS: readonly Conflict[] = []

export default function App() {
  const [mission, setMission] = useState<Mission>(EMPTY_MISSION)
  const [selectedAssetId, setSelectedAssetId] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [speed, setSpeed] = useState(DEFAULT_SPEED)
  const rehearsal = useRehearsal()
  const analysis = useAnalysis()
  const [showTraffic, setShowTraffic] = useState(false)
  const [showOnGround, setShowOnGround] = useState(false)
  // Live traffic follows the camera, not the mission: only what's on screen is fetched and drawn.
  const [viewRect, setViewRect] = useState<ViewRect | null>(null)
  const trafficView = useMemo(() => trafficViewFor(viewRect), [viewRect])
  const inView = trafficView.kind === 'ok' ? trafficView : null
  const traffic = useTraffic(showTraffic, inView?.request ?? null)
  // Memoized: the map redraws aircraft when this array changes, not on every rehearsal frame.
  const drawn = useMemo(
    () =>
      aircraftToDraw(traffic.snapshot?.aircraft ?? [], inView?.view ?? null, {
        includeOnGround: showOnGround,
      }),
    [traffic.snapshot, inView, showOnGround],
  )
  const deconflict = useDeconflict()
  const [taskMode, setTaskMode] = useState(false)
  const connect = useConnect(handleReplan)
  // Results belong to the mission they were run on; any edit or import makes a new mission
  // object, which hides the old results and their map points.
  const currentAnalysis = analysisFor(analysis, mission)
  const currentDeconflict = deconflictFor(deconflict, mission)

  async function loadFile(file: File) {
    try {
      const loaded = await readMissionFile(file)
      rehearsal.stop() // drones from the old mission shouldn't fly over the new one
      setMission(loaded)
      setSelectedAssetId(loaded.routes[0]?.assetId ?? null)
      setError(null)
    } catch (e) {
      console.error('Import failed', e)
      setError(e instanceof Error ? e.message : String(e))
    }
  }

  function handleMapClick(latDeg: number, lonDeg: number) {
    if (taskMode && selectedAssetId) {
      setTaskMode(false) // one task per click; press the button again for another
      connect.sendTask({
        mission,
        flyable: flyableMission(mission),
        assetId: selectedAssetId,
        latDeg,
        lonDeg,
        frame: rehearsal.frame,
      })
      return
    }
    handleAddWaypoint(latDeg, lonDeg)
  }

  /** A verified re-plan from a CoT task. Only applied to the plan the task was sent for. */
  function handleReplan(route: Route, sentFor: Mission) {
    if (mission !== sentFor) {
      setError('The plan changed while the task was being re-planned; send the task again.')
      return
    }
    try {
      setMission(replaceRoute(sentFor, route))
      setError(null)
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e))
    }
  }

  function handleAddWaypoint(latDeg: number, lonDeg: number) {
    if (!selectedAssetId) {
      setError('Pick a route (or add one) before clicking the map.')
      return
    }
    const point = { latDeg, lonDeg, altM: DEFAULT_NEW_WAYPOINT_ALT_M }
    setMission((m) => appendWaypoint(m, selectedAssetId, point, DEFAULT_CRUISE_SPEED_MPS))
  }

  function handleRemoveWaypoint(assetId: string, index: number) {
    setMission((m) => removeWaypoint(m, assetId, index, DEFAULT_CRUISE_SPEED_MPS))
  }

  function handleAddRoute() {
    const result = addRoute(mission)
    setMission(result.mission)
    setSelectedAssetId(result.assetId)
  }

  function handleApplyFix(resolution: Resolution) {
    try {
      setMission((m) => replaceRoute(m, resolution.route))
      setError(null)
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e))
    }
  }

  function handleSpeedChange(next: number) {
    setSpeed(next)
    rehearsal.setSpeed(next)
  }

  function handleFileInput(e: ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0]
    if (file) void loadFile(file)
    e.target.value = '' // lets the same file be picked again
  }

  function handleDrop(e: DragEvent) {
    e.preventDefault()
    const file = e.dataTransfer.files[0]
    if (file) void loadFile(file)
  }

  // Import/edit problems take priority; otherwise show the simulator's errors, if any.
  const shownError =
    error ??
    rehearsal.error ??
    currentAnalysis.error ??
    currentDeconflict.error ??
    connect.error ??
    (showTraffic ? traffic.error : null)

  return (
    <div className="app" onDragOver={(e) => e.preventDefault()} onDrop={handleDrop}>
      <MissionMap
        mission={mission}
        selectedAssetId={selectedAssetId}
        frame={rehearsal.frame}
        failurePoints={currentAnalysis.report?.failurePoints ?? NO_FAILURE_POINTS}
        aircraft={drawn.shown}
        conflicts={currentDeconflict.report?.conflicts ?? NO_CONFLICTS}
        onAddWaypoint={handleMapClick}
        onRemoveWaypoint={handleRemoveWaypoint}
        onViewChange={setViewRect}
      />
      <aside className="panel">
        <h1>{mission.name}</h1>
        <label className="button">
          Import KML/KMZ
          <input type="file" accept=".kml,.kmz" onChange={handleFileInput} hidden />
        </label>
        <button className="button" onClick={handleAddRoute}>Add route</button>
        <ul className="routes">
          {mission.routes.map((r) => (
            <li key={r.assetId}>
              <button
                className={r.assetId === selectedAssetId ? 'route selected' : 'route'}
                onClick={() => setSelectedAssetId(r.assetId)}
              >
                {r.assetId} · {r.waypoints.length} wp
              </button>
            </li>
          ))}
        </ul>
        <p className="hint">Click map: add waypoint · Right-click waypoint: delete · Drop a file anywhere</p>
        {mission.keepOutZones.length > 0 && <p className="hint">{mission.keepOutZones.length} keep-out zone(s)</p>}
        <RehearsalPanel
          mission={mission}
          rehearsal={rehearsal}
          speed={speed}
          onSpeedChange={handleSpeedChange}
        />
        <AnalysisPanel mission={mission} analysis={analysis} current={currentAnalysis} />
        <AirspacePanel
          mission={mission}
          showTraffic={showTraffic}
          onShowTrafficChange={setShowTraffic}
          showOnGround={showOnGround}
          onShowOnGroundChange={setShowOnGround}
          traffic={traffic}
          trafficView={trafficView}
          drawn={drawn}
          deconflict={deconflict}
          current={currentDeconflict}
          onApplyFix={handleApplyFix}
        />
        <ConnectPanel
          mission={mission}
          selectedAssetId={selectedAssetId}
          frame={rehearsal.frame}
          connect={connect}
          taskMode={taskMode}
          onTaskModeChange={setTaskMode}
        />
        {shownError && <p role="alert" className="error">{shownError}</p>}
      </aside>
    </div>
  )
}
