import { useState, type ChangeEvent, type DragEvent } from 'react'
import { MissionMap } from './map/MissionMap'
import { addRoute, appendWaypoint, DEFAULT_NEW_WAYPOINT_ALT_M, removeWaypoint } from './domain/editing'
import type { Mission } from './domain/mission'
import { DEFAULT_CRUISE_SPEED_MPS } from './import/kml'
import { readMissionFile } from './import/readMissionFile'
import './App.css'

const EMPTY_MISSION: Mission = { name: 'Untitled mission', routes: [], keepOutZones: [] }

export default function App() {
  const [mission, setMission] = useState<Mission>(EMPTY_MISSION)
  const [selectedAssetId, setSelectedAssetId] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)

  async function loadFile(file: File) {
    try {
      const loaded = await readMissionFile(file)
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

  return (
    <div className="app" onDragOver={(e) => e.preventDefault()} onDrop={handleDrop}>
      <MissionMap
        mission={mission}
        selectedAssetId={selectedAssetId}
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
        {error && <p role="alert" className="error">{error}</p>}
      </aside>
    </div>
  )
}
