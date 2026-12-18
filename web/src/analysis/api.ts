/**
 * POST /api/analyze. Same origin as the page; Vite's dev server proxies /api to the Python sim.
 */
import type { Mission } from '../domain/mission'
import { SERVER_DOWN_MESSAGE } from '../sim/useRehearsal'
import { ServerMessageError } from '../sim/validate'
import { parseBatchReport, type BatchReport, type Preset } from './report'

export const ANALYZE_PATH = '/api/analyze'
/** Gateway errors: the proxy is up but the sim behind it isn't answering. */
const SERVER_DOWN_STATUSES: ReadonlySet<number> = new Set([502, 503, 504])

export interface AnalyzeParams {
  readonly mission: Mission
  readonly preset: Preset
  readonly runs: number
  readonly seed: number
}

/** Runs the batch on the server. Throws an Error whose message is ready to show the user. */
export async function requestAnalysis(
  params: AnalyzeParams,
  signal?: AbortSignal,
): Promise<BatchReport> {
  let response: Response
  try {
    response = await fetch(ANALYZE_PATH, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(params),
      signal,
    })
  } catch (error) {
    if (signal?.aborted) throw error
    throw new Error(SERVER_DOWN_MESSAGE) // network failure: nothing is listening
  }
  const body: unknown = await response.json().catch(() => null)
  if (!response.ok) throw new Error(errorMessage(response.status, body))
  try {
    return parseBatchReport(body)
  } catch (error) {
    const detail = error instanceof ServerMessageError ? error.message : String(error)
    throw new Error(`The simulator sent an unexpected report: ${detail}`)
  }
}

/** A user-facing message for a failed response: the server's own words when it gave some. */
export function errorMessage(status: number, body: unknown): string {
  if (SERVER_DOWN_STATUSES.has(status)) return SERVER_DOWN_MESSAGE
  const detail = typeof body === 'object' && body !== null ? (body as { detail?: unknown }).detail : null
  if (typeof detail === 'string' && detail.length > 0) return detail
  return `Analysis failed (HTTP ${status})`
}
