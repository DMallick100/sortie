/**
 * Dev-only start view: http://localhost:5173/?view=37.33,-121.89,60 opens the camera looking
 * straight down at lat 37.33, lon -121.89 from 60 km up. Handy for checking live traffic in a
 * given place without dragging the globe there. MissionMap ignores it in production builds.
 */
const MAX_HEIGHT_KM = 40_000

export interface DevView {
  readonly latDeg: number
  readonly lonDeg: number
  readonly heightKm: number
}

/** `?view=lat,lon,heightKm` from a URL query string, or null if absent or invalid. */
export function parseDevView(search: string): DevView | null {
  const raw = new URLSearchParams(search).get('view')
  if (!raw) return null
  const parts = raw.split(',').map(Number)
  if (parts.length !== 3 || !parts.every(Number.isFinite)) return null
  const [latDeg, lonDeg, heightKm] = parts
  if (Math.abs(latDeg) > 90 || Math.abs(lonDeg) > 180) return null
  if (heightKm <= 0 || heightKm > MAX_HEIGHT_KM) return null
  return { latDeg, lonDeg, heightKm }
}
