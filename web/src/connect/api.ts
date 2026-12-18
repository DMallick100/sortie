/**
 * The CoT endpoints (sim/src/sortie/cot_routes.py). Same origin; Vite proxies /api to the sim.
 */
import type { Mission } from '../domain/mission'
import { fetchJson } from '../sim/http'
import { parseIngestResult, parsePreview, type CotPreview, type IngestResult } from './ingest'
import type { PreviewVehicle } from './preview'
import { parseCotStatus, type CotStatus } from './status'

export const COT_STATUS_PATH = '/api/cot/status'
export const COT_PREVIEW_PATH = '/api/cot/preview'
export const COT_INGEST_PATH = '/api/cot/ingest'

export interface IngestParams {
  readonly xml: string
  /** With a mission, a task comes back with a verified re-plan. */
  readonly mission?: Mission
  /** Rehearsal clock (T+ seconds), so the target goes before the drone's next waypoint. */
  readonly missionTSec?: number
}

function postJson(body: unknown, signal?: AbortSignal): RequestInit {
  return { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body), signal }
}

export function fetchCotStatus(signal?: AbortSignal): Promise<CotStatus> {
  return fetchJson(COT_STATUS_PATH, { signal }, parseCotStatus, 'CoT status')
}

export function previewCot(vehicle: PreviewVehicle, signal?: AbortSignal): Promise<CotPreview> {
  return fetchJson(COT_PREVIEW_PATH, postJson({ vehicle, simulated: true }, signal), parsePreview, 'CoT preview')
}

export function ingestCot(params: IngestParams, signal?: AbortSignal): Promise<IngestResult> {
  return fetchJson(COT_INGEST_PATH, postJson(params, signal), parseIngestResult, 'CoT ingest')
}
