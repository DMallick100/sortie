import { afterEach, describe, expect, it, vi } from 'vitest'
import { SERVER_DOWN_MESSAGE } from '../sim/useRehearsal'
import { DECONFLICT_PATH, fetchTraffic, requestDeconflict, TRAFFIC_PATH } from './api'
import { DECONFLICT_JSON, TRAFFIC_JSON } from './fixtures'

const BOX = { lamin: 39.4, lomin: -87.94, lamax: 41.45, lomax: -85.91 }
const PARAMS = { mission: { name: 'm', routes: [], keepOutZones: [] }, groundElevationM: 185, includeTraffic: true }

function respondWith(status: number, body: unknown) {
  const fetchMock = vi.fn().mockResolvedValue(new Response(JSON.stringify(body), { status }))
  vi.stubGlobal('fetch', fetchMock)
  return fetchMock
}

afterEach(() => vi.unstubAllGlobals())

describe('fetchTraffic', () => {
  it('asks for the box in the query string and validates the answer', async () => {
    const fetchMock = respondWith(200, TRAFFIC_JSON)
    const snapshot = await fetchTraffic(BOX)
    expect(snapshot.aircraft).toHaveLength(2)
    const url = new URL(fetchMock.mock.calls[0][0], 'http://x')
    expect(url.pathname).toBe(TRAFFIC_PATH)
    expect(Object.fromEntries(url.searchParams)).toEqual({ lamin: '39.4', lomin: '-87.94', lamax: '41.45', lomax: '-85.91' })
  })

  it('says to start the simulator when the proxy gets no answer', async () => {
    respondWith(502, null)
    await expect(fetchTraffic(BOX)).rejects.toThrow(SERVER_DOWN_MESSAGE)
  })
})

describe('requestDeconflict', () => {
  it('posts the mission and returns the validated report', async () => {
    const fetchMock = respondWith(200, DECONFLICT_JSON)
    const report = await requestDeconflict(PARAMS)
    expect(report.conflicts).toHaveLength(3)
    const [url, init] = fetchMock.mock.calls[0]
    expect(url).toBe(DECONFLICT_PATH)
    expect(JSON.parse(init.body)).toEqual(PARAMS)
  })

  it("passes the server's validation message through", async () => {
    respondWith(422, { detail: 'groundElevationM must be between -500 and 6000 m' })
    await expect(requestDeconflict(PARAMS)).rejects.toThrow('groundElevationM must be between')
  })

  it('names the call when the status has no detail', async () => {
    respondWith(500, {})
    await expect(requestDeconflict(PARAMS)).rejects.toThrow('Conflict check failed (HTTP 500)')
  })

  it('rejects a malformed report with a clear message', async () => {
    respondWith(200, { ...DECONFLICT_JSON, conflicts: 'none' })
    await expect(requestDeconflict(PARAMS)).rejects.toThrow(/unexpected conflict check result: Expected conflicts/)
  })

  it('says to start the simulator when nothing is listening', async () => {
    vi.stubGlobal('fetch', vi.fn().mockRejectedValue(new TypeError('Failed to fetch')))
    await expect(requestDeconflict(PARAMS)).rejects.toThrow(SERVER_DOWN_MESSAGE)
  })
})
