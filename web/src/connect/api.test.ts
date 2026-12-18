import { afterEach, describe, expect, it, vi } from 'vitest'
import { SERVER_DOWN_MESSAGE } from '../sim/useRehearsal'
import { COT_INGEST_PATH, COT_PREVIEW_PATH, COT_STATUS_PATH, fetchCotStatus, ingestCot, previewCot } from './api'
import { STATUS_MULTICAST, TASK_RESULT } from './fixtures'

const VEHICLE = { assetId: 'uas-1', latDeg: 40.41, lonDeg: -86.93, altM: 120, headingDeg: 0, speedMps: 0, batteryFrac: 1 }

function respondWith(status: number, body: unknown) {
  const fetchMock = vi.fn().mockResolvedValue(new Response(JSON.stringify(body), { status }))
  vi.stubGlobal('fetch', fetchMock)
  return fetchMock
}

afterEach(() => vi.unstubAllGlobals())

describe('CoT api', () => {
  it('fetches the status', async () => {
    const fetchMock = respondWith(200, STATUS_MULTICAST)
    expect((await fetchCotStatus()).host).toBe('239.2.3.1')
    expect(fetchMock.mock.calls[0][0]).toBe(COT_STATUS_PATH)
  })

  it('posts the vehicle for a simulated preview', async () => {
    const fetchMock = respondWith(200, { xml: '<event/>', uid: 'sortie-uas-1', type: 'a-f-A-M-F-Q' })
    expect((await previewCot(VEHICLE)).xml).toBe('<event/>')
    const [url, init] = fetchMock.mock.calls[0]
    expect(url).toBe(COT_PREVIEW_PATH)
    expect(JSON.parse(init.body)).toEqual({ vehicle: VEHICLE, simulated: true })
  })

  it('posts the CoT xml with the mission and rehearsal time', async () => {
    const fetchMock = respondWith(200, TASK_RESULT)
    const mission = { name: 'm', routes: [], keepOutZones: [] }
    const result = await ingestCot({ xml: '<event/>', mission, missionTSec: 42 })
    expect(result.kind).toBe('task')
    const [url, init] = fetchMock.mock.calls[0]
    expect(url).toBe(COT_INGEST_PATH)
    expect(JSON.parse(init.body)).toEqual({ xml: '<event/>', mission, missionTSec: 42 })
  })

  it("passes the server's rejection through", async () => {
    respondWith(422, { detail: 'CoT events may not contain a DTD or entity declarations' })
    await expect(ingestCot({ xml: '<!DOCTYPE x>' })).rejects.toThrow('may not contain a DTD')
  })

  it('says to start the simulator when the proxy gets no answer', async () => {
    respondWith(502, null)
    await expect(fetchCotStatus()).rejects.toThrow(SERVER_DOWN_MESSAGE)
  })
})
