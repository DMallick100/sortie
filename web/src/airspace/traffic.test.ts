import { describe, expect, it } from 'vitest'
import { TRAFFIC_JSON } from './fixtures'
import { parseTrafficSnapshot } from './traffic'

describe('parseTrafficSnapshot', () => {
  it('accepts a live snapshot, keeping unknown values as null', () => {
    const snapshot = parseTrafficSnapshot(TRAFFIC_JSON)
    expect(snapshot.source).toBe('live')
    expect(snapshot.aircraft).toHaveLength(2)
    expect(snapshot.aircraft[0].callsign).toBe('SWA1483')
    expect(snapshot.aircraft[1]).toMatchObject({ callsign: null, altM: null, trackDeg: null, onGround: true })
    expect(snapshot.bbox).toEqual({ lamin: 39.4, lomin: -87.94, lamax: 41.45, lomax: -85.91 })
    expect(snapshot.credits).toEqual({ usedTodayEstimate: 12, remaining: 388, dailyLimit: 400 })
  })

  it.each([
    [{ ...TRAFFIC_JSON, source: 'fake' }, /Unknown traffic source: fake/],
    [{ ...TRAFFIC_JSON, aircraft: 'none' }, /Expected aircraft to be a list/],
    [{ ...TRAFFIC_JSON, notice: 5 }, /Expected notice to be a string/],
    [{ ...TRAFFIC_JSON, aircraft: [{ ...TRAFFIC_JSON.aircraft[0], onGround: 'no' }] }, /onGround to be true or false/],
    [{ ...TRAFFIC_JSON, aircraft: [{ ...TRAFFIC_JSON.aircraft[0], altM: 'high' }] }, /Expected altM to be a number/],
    [null, /Expected traffic to be an object/],
    [{ ...TRAFFIC_JSON, bbox: undefined }, /Expected bbox to be an object/],
    [{ ...TRAFFIC_JSON, bbox: { ...TRAFFIC_JSON.bbox, lomax: 'east' } }, /Expected lomax to be a number/],
    [{ ...TRAFFIC_JSON, credits: { ...TRAFFIC_JSON.credits, usedTodayEstimate: null } }, /usedTodayEstimate/],
  ])('rejects %#', (data, message) => {
    expect(() => parseTrafficSnapshot(data)).toThrow(message)
  })
})
