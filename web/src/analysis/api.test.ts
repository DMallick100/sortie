import { afterEach, describe, expect, it, vi } from 'vitest'
import { SERVER_DOWN_MESSAGE } from '../sim/useRehearsal'
import { ANALYZE_PATH, errorMessage, requestAnalysis } from './api'
import { REPORT_JSON } from './fixtures'

const PARAMS = {
  mission: { name: 'm', routes: [], keepOutZones: [] },
  preset: 'contested',
  runs: 100,
  seed: 1,
} as const

function respondWith(status: number, body: unknown) {
  const fetchMock = vi.fn().mockResolvedValue(new Response(JSON.stringify(body), { status }))
  vi.stubGlobal('fetch', fetchMock)
  return fetchMock
}

afterEach(() => vi.unstubAllGlobals())

describe('requestAnalysis', () => {
  it('posts the request as JSON and returns the validated report', async () => {
    const fetchMock = respondWith(200, REPORT_JSON)
    const report = await requestAnalysis(PARAMS)
    expect(report.successes).toBe(72)
    const [url, init] = fetchMock.mock.calls[0]
    expect(url).toBe(ANALYZE_PATH)
    expect(init.method).toBe('POST')
    expect(JSON.parse(init.body)).toEqual(PARAMS)
  })

  it("passes the server's validation message through", async () => {
    respondWith(422, { detail: 'runs must be between 1 and 1000' })
    await expect(requestAnalysis(PARAMS)).rejects.toThrow('runs must be between 1 and 1000')
  })

  it('says to start the simulator when nothing answers', async () => {
    vi.stubGlobal('fetch', vi.fn().mockRejectedValue(new TypeError('Failed to fetch')))
    await expect(requestAnalysis(PARAMS)).rejects.toThrow(SERVER_DOWN_MESSAGE)
  })

  it('rejects a malformed report with a clear message', async () => {
    respondWith(200, { ...REPORT_JSON, successRate: 'lots' })
    await expect(requestAnalysis(PARAMS)).rejects.toThrow(/unexpected analysis result: Expected successRate/)
  })

  it('rethrows aborts untouched so callers can ignore them', async () => {
    const controller = new AbortController()
    controller.abort()
    const abort = new DOMException('aborted', 'AbortError')
    vi.stubGlobal('fetch', vi.fn().mockRejectedValue(abort))
    await expect(requestAnalysis(PARAMS, controller.signal)).rejects.toBe(abort)
  })
})

describe('errorMessage', () => {
  it.each([
    [502, null, SERVER_DOWN_MESSAGE],
    [504, { detail: 'ignored' }, SERVER_DOWN_MESSAGE],
    [422, { detail: 'Unknown preset' }, 'Unknown preset'],
    [500, { detail: '' }, 'Analysis failed (HTTP 500)'],
    [500, 'oops', 'Analysis failed (HTTP 500)'],
  ])('HTTP %s with %j -> %s', (status, body, expected) => {
    expect(errorMessage(status, body)).toBe(expected)
  })
})
