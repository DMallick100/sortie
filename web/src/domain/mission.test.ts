import { describe, expect, it } from 'vitest'
import { haversineM, routeLengthM, validateRoute, type Route } from './mission'

const wp = (latDeg: number, lonDeg: number, tSec: number) => ({ latDeg, lonDeg, altM: 100, tSec })

describe('haversineM', () => {
  it('returns ~111.2 km for one degree of latitude', () => {
    expect(haversineM(wp(0, 0, 0), wp(1, 0, 1))).toBeCloseTo(111_195, -1)
  })

  it('returns 0 for identical points', () => {
    expect(haversineM(wp(40.4, -86.9, 0), wp(40.4, -86.9, 1))).toBe(0)
  })
})

describe('routeLengthM', () => {
  it('sums leg lengths', () => {
    const route: Route = { assetId: 'uas-1', waypoints: [wp(0, 0, 0), wp(1, 0, 10), wp(2, 0, 20)] }
    expect(routeLengthM(route)).toBeCloseTo(2 * 111_195, -1)
  })

  it('is 0 for a single waypoint', () => {
    expect(routeLengthM({ assetId: 'uas-1', waypoints: [wp(0, 0, 0)] })).toBe(0)
  })
})

describe('validateRoute', () => {
  it('accepts a well-formed route', () => {
    expect(validateRoute({ assetId: 'uas-1', waypoints: [wp(0, 0, 0), wp(0, 1, 60)] })).toEqual([])
  })

  it('rejects out-of-range coordinates, non-increasing time, and too few waypoints', () => {
    expect(validateRoute({ assetId: 'a', waypoints: [wp(95, 0, 0)] })).toEqual([
      'a: needs at least 2 waypoints',
      'a[0]: latitude out of range',
    ])
    expect(validateRoute({ assetId: 'b', waypoints: [wp(0, 0, 10), wp(0, 190, 10)] })).toEqual([
      'b[1]: longitude out of range',
      'b[1]: time must increase along the route',
    ])
  })

  it('accepts an optional launch delay up to an hour and rejects anything else', () => {
    const waypoints = [wp(0, 0, 0), wp(0, 1, 60)]
    expect(validateRoute({ assetId: 'c', waypoints, launchDelaySec: 90 })).toEqual([])
    for (const bad of [-1, 3601, Number.NaN]) {
      expect(validateRoute({ assetId: 'c', waypoints, launchDelaySec: bad })).toEqual([
        'c: launch delay must be 0 to 3600 s',
      ])
    }
  })
})
