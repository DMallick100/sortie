import { describe, expect, it } from 'vitest'
import type { Mission } from '../domain/mission'
import type { FrameMessage } from '../sim/messages'
import { REPLAN } from './fixtures'
import { describeReplan, formatAddedDistance, formatAddedTime, formatXmlForDisplay, previewVehicle } from './preview'

const MISSION: Mission = {
  name: 'm',
  routes: [
    { assetId: 'uas-1', waypoints: [{ latDeg: 40.41, lonDeg: -86.93, altM: 120, tSec: 0 }] },
    { assetId: 'empty', waypoints: [] },
  ],
  keepOutZones: [],
}

const FRAME: FrameMessage = {
  type: 'frame',
  tSec: 42,
  vehicles: [
    { assetId: 'uas-1', latDeg: 40.5, lonDeg: -86.8, altM: 150, headingDeg: 45, speedMps: 15, batteryFrac: 0.7, status: 'flying' },
  ],
}

describe('previewVehicle', () => {
  it('uses the live rehearsal position when there is one', () => {
    expect(previewVehicle(MISSION, 'uas-1', FRAME)).toEqual({
      assetId: 'uas-1', latDeg: 40.5, lonDeg: -86.8, altM: 150, headingDeg: 45, speedMps: 15, batteryFrac: 0.7,
    })
  })

  it('parks the drone at its launch point otherwise', () => {
    expect(previewVehicle(MISSION, 'uas-1', null)).toEqual({
      assetId: 'uas-1', latDeg: 40.41, lonDeg: -86.93, altM: 120, headingDeg: 0, speedMps: 0, batteryFrac: 1,
    })
  })

  it('returns null for a route with no waypoints or an unknown drone', () => {
    expect(previewVehicle(MISSION, 'empty', FRAME)).toBeNull()
    expect(previewVehicle(MISSION, 'nope', null)).toBeNull()
  })
})

describe('formatting', () => {
  it.each([
    [1955.08, '+1.96 km'],
    [420.4, '+420 m'],
    [-12, '−12 m'],
  ])('distance %s', (m, text) => expect(formatAddedDistance(m)).toBe(text))

  it.each([
    [130.29, '+2 min 10 s'],
    [45, '+45 s'],
    [-5, '−5 s'],
  ])('time %s', (s, text) => expect(formatAddedTime(s)).toBe(text))

  it('describes a feasible re-plan', () => {
    expect(describeReplan(REPLAN)).toBe(
      'Re-planned uas-1: investigate point is waypoint 2 (+1.96 km, +2 min 10 s), finishes T+08:09',
    )
  })

  it('explains an infeasible re-plan', () => {
    const bad = { ...REPLAN, feasible: false, reason: "uas-1 can't finish the new route: it ends battery_depleted" }
    expect(describeReplan(bad)).toBe("Can't re-plan uas-1: uas-1 can't finish the new route: it ends battery_depleted")
    expect(describeReplan({ ...bad, reason: null })).toBe("Can't re-plan uas-1: complete")
  })

  it('puts one element per line for display', () => {
    expect(formatXmlForDisplay('<a><b/> <c/></a>')).toBe('<a>\n<b/>\n<c/>\n</a>')
  })
})
