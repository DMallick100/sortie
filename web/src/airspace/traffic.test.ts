import { describe, expect, it } from 'vitest'
import type { Mission } from '../domain/mission'
import { TRAFFIC_JSON } from './fixtures'
import { parseTrafficSnapshot, trafficBox } from './traffic'

describe('parseTrafficSnapshot', () => {
  it('accepts a live snapshot, keeping unknown values as null', () => {
    const snapshot = parseTrafficSnapshot(TRAFFIC_JSON)
    expect(snapshot.source).toBe('live')
    expect(snapshot.aircraft).toHaveLength(2)
    expect(snapshot.aircraft[0].callsign).toBe('SWA1483')
    expect(snapshot.aircraft[1]).toMatchObject({ callsign: null, altM: null, trackDeg: null, onGround: true })
  })

  it.each([
    [{ ...TRAFFIC_JSON, source: 'fake' }, /Unknown traffic source: fake/],
    [{ ...TRAFFIC_JSON, aircraft: 'none' }, /Expected aircraft to be a list/],
    [{ ...TRAFFIC_JSON, notice: 5 }, /Expected notice to be a string/],
    [{ ...TRAFFIC_JSON, aircraft: [{ ...TRAFFIC_JSON.aircraft[0], onGround: 'no' }] }, /onGround to be true or false/],
    [{ ...TRAFFIC_JSON, aircraft: [{ ...TRAFFIC_JSON.aircraft[0], altM: 'high' }] }, /Expected altM to be a number/],
    [null, /Expected traffic to be an object/],
  ])('rejects %#', (data, message) => {
    expect(() => parseTrafficSnapshot(data)).toThrow(message)
  })
})

describe('trafficBox', () => {
  const mission: Mission = {
    name: 'm',
    routes: [{ assetId: 'a', waypoints: [{ latDeg: 40.41, lonDeg: -86.94, altM: 0, tSec: 0 }] }],
    keepOutZones: [{ id: 'z', polygon: [[40.437, -86.91]], floorM: 0, ceilingM: 100 }],
  }

  it('covers every waypoint and zone corner plus the margin', () => {
    const box = trafficBox(mission, 1)
    expect(box?.lamin).toBeCloseTo(39.41)
    expect(box?.lamax).toBeCloseTo(41.437)
    expect(box?.lomin).toBeCloseTo(-87.94)
    expect(box?.lomax).toBeCloseTo(-85.91)
  })

  it('clamps to the globe and is null for an empty mission', () => {
    const huge = trafficBox(mission, 200)
    expect(huge).toMatchObject({ lamin: -90, lomin: -180, lamax: 90 })
    expect(huge?.lomax).toBeCloseTo(113.09)
    expect(trafficBox({ name: 'e', routes: [], keepOutZones: [] })).toBeNull()
  })
})
