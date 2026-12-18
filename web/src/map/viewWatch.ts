/**
 * Tells the app what part of the globe the camera shows, once the camera has settled: after
 * each camera.moveEnd, wait VIEW_SETTLE_MS for more movement, then report. Null means the
 * camera sees no ground (looking at sky, or the globe is off screen).
 */
import { Math as CesiumMath, type Viewer } from 'cesium'
import type { ViewRect } from '../airspace/viewport'

/** A drag or scroll often pauses briefly; wait this long so one gesture is one fetch. */
export const VIEW_SETTLE_MS = 750

/** Starts watching; returns a function that stops. Reports the starting view too. */
export function watchView(viewer: Viewer, onChange: (rect: ViewRect | null) => void): () => void {
  let timer: ReturnType<typeof setTimeout> | undefined
  const report = () => {
    if (!viewer.isDestroyed()) onChange(currentViewRect(viewer))
  }
  const schedule = () => {
    clearTimeout(timer)
    timer = setTimeout(report, VIEW_SETTLE_MS)
  }
  const removeListener = viewer.camera.moveEnd.addEventListener(schedule)
  schedule()
  return () => {
    clearTimeout(timer)
    removeListener()
  }
}

function currentViewRect(viewer: Viewer): ViewRect | null {
  const rect = viewer.camera.computeViewRectangle(viewer.scene.globe.ellipsoid)
  if (!rect) return null
  return {
    west: CesiumMath.toDegrees(rect.west),
    south: CesiumMath.toDegrees(rect.south),
    east: CesiumMath.toDegrees(rect.east),
    north: CesiumMath.toDegrees(rect.north),
  }
}
