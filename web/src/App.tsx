import { useState, type ChangeEvent, type DragEvent } from 'react'
import { AnalysisPanel } from './analysis/AnalysisPanel'
import type { FailurePoint } from './analysis/report'
import { analysisFor, useAnalysis } from './analysis/useAnalysis'
import { MissionMap } from './map/MissionMap'
import { addRoute, appendWaypoint, DEFAULT_NEW_WAYPOINT_ALT_M, removeWaypoint } from './domain/editing'
import type { Mission } from './domain/mission'
import { DEFAULT_CRUISE_SPEED_MPS } from './import/kml'
import { readMissionFile } from './import/readMissionFile'
import { RehearsalPanel } from './sim/RehearsalPanel'
import { useRehearsal } from './sim/useRehearsal'
import './App.css'

const EMPTY_MISSION: Mission = { name: 'Untitled mission', routes: [], keepOutZones: [] }
const DEFAULT_SPEED = 10
const NO_FAILURE_POINTS: readonly FailurePoint[] = []

export default function App() {
  const [mission, setMission] = useState<Mission>(EMPTY_MISSION)
  const [selectedAssetId, setSelectedAssetId] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [speed, setSpeed] = useState(DEFAULT_SPEED)
  const rehearsal = useRehearsal()
  const analysis = useAnalysis()
  // Results belong to the mission they were run on; any edit or import makes a new mission
  // object, which hides the old results and their map points.
  const currentAnalysis = analysisFor(analysis, mission)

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
  const shownError = error ?? rehearsal.error ?? currentAnalysis.error

  return (
    <div className="app" onDragOver={(e) => e.preventDefault()} onDrop={handleDrop}>
      <MissionMap
        mission={mission}
        selectedAssetId={selectedAssetId}
        frame={rehearsal.frame}
        failurePoints={currentAnalysis.report?.failurePoints ?? NO_FAILURE_POINTS}
        onAddWaypoint={handleAddWaypoint}
        onRemoveWaypoint={handleRemoveWaypoint}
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
        {shownError && <p role="alert" className="error">{shownError}</p>}
      </aside>
    </div>
  )
}
