/**
 * POST /api/analyze. Same origin as the page; Vite's dev server proxies /api to the Python sim.
 */
import type { Mission } from '../domain/mission'
import { fetchJson, httpErrorMessage } from '../sim/http'
import { parseBatchReport, type BatchReport, type Preset } from './report'

export const ANALYZE_PATH = '/api/analyze'
const WHAT = 'Analysis'

export interface AnalyzeParams {
  readonly mission: Mission
  readonly preset: Preset
  readonly runs: number
  readonly seed: number
}

/** Runs the batch on the server. Throws an Error whose message is ready to show the user. */
export function requestAnalysis(params: AnalyzeParams, signal?: AbortSignal): Promise<BatchReport> {
  const init: RequestInit = {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(params),
    signal,
  }
  return fetchJson(ANALYZE_PATH, init, parseBatchReport, WHAT)
}

/** A user-facing message for a failed analysis response. */
export function errorMessage(status: number, body: unknown): string {
  return httpErrorMessage(status, body, WHAT)
}
