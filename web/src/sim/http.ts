/**
 * JSON over HTTP to the simulator, same origin (Vite proxies /api to it in dev). Every failure
 * becomes an Error whose message is ready to show the user; aborts are rethrown untouched.
 */
import { SERVER_DOWN_MESSAGE } from './useRehearsal'
import { ServerMessageError } from './validate'

/** Gateway errors: the proxy is up but the sim behind it isn't answering. */
const SERVER_DOWN_STATUSES: ReadonlySet<number> = new Set([502, 503, 504])

/** Fetches `url`, then checks the body with `parse`. `what` names the call in error messages. */
export async function fetchJson<T>(
  url: string,
  init: RequestInit,
  parse: (body: unknown) => T,
  what: string,
): Promise<T> {
  let response: Response
  try {
    response = await fetch(url, init)
  } catch (error) {
    if (init.signal?.aborted) throw error
    throw new Error(SERVER_DOWN_MESSAGE) // network failure: nothing is listening
  }
  const body: unknown = await response.json().catch(() => null)
  if (!response.ok) throw new Error(httpErrorMessage(response.status, body, what))
  try {
    return parse(body)
  } catch (error) {
    const detail = error instanceof ServerMessageError ? error.message : String(error)
    throw new Error(`The simulator sent an unexpected ${what.toLowerCase()} result: ${detail}`)
  }
}

/** A user-facing message for a failed response: the server's own words when it gave some. */
export function httpErrorMessage(status: number, body: unknown, what: string): string {
  if (SERVER_DOWN_STATUSES.has(status)) return SERVER_DOWN_MESSAGE
  const detail = typeof body === 'object' && body !== null ? (body as { detail?: unknown }).detail : null
  if (typeof detail === 'string' && detail.length > 0) return detail
  return `${what} failed (HTTP ${status})`
}
