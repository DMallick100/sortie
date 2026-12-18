/**
 * GET /api/traffic and POST /api/deconflict. Same origin; Vite proxies /api to the Python sim.
 */
import type { Mission } from '../domain/mission'
import { fetchJson } from '../sim/http'
import { parseDeconflictReport, type DeconflictReport } from './report'
import { parseTrafficSnapshot, type BoundingBox, type TrafficSnapshot } from './traffic'

export const TRAFFIC_PATH = '/api/traffic'
export const DECONFLICT_PATH = '/api/deconflict'

export interface DeconflictParams {
  readonly mission: Mission
  /** Height of the launch area above sea level, so drone and aircraft altitudes compare. */
  readonly groundElevationM: number
  readonly includeTraffic: boolean
}

export function fetchTraffic(box: BoundingBox, signal?: AbortSignal): Promise<TrafficSnapshot> {
  const query = new URLSearchParams({
    lamin: String(box.lamin),
    lomin: String(box.lomin),
    lamax: String(box.lamax),
    lomax: String(box.lomax),
  })
  return fetchJson(`${TRAFFIC_PATH}?${query}`, { signal }, parseTrafficSnapshot, 'Traffic')
}

export function requestDeconflict(
  params: DeconflictParams,
  signal?: AbortSignal,
): Promise<DeconflictReport> {
  const init: RequestInit = {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(params),
    signal,
  }
  return fetchJson(DECONFLICT_PATH, init, parseDeconflictReport, 'Conflict check')
}
