import { describe, expect, it } from 'vitest'
import { addRoute, appendWaypoint, removeWaypoint, replaceRoute, retime } from './editing'
import { haversineM, type Mission } from './mission'

const p = (latDeg: number, lonDeg: number) => ({ latDeg, lonDeg, altM: 100 })
const mission: Mission = {
  name: 'm',
  keepOutZones: [],
  routes: [{ assetId: 'uas-1', waypoints: retime([p(0, 0), p(0, 1)], 10) }],
}

describe('retime', () => {
  it('starts at 0 and accumulates distance / speed', () => {
    const [a, b] = retime([p(0, 0), p(1, 0)], 10)
    expect(a.tSec).toBe(0)
    expect(b.tSec).toBeCloseTo(haversineM(a, b) / 10, 6)
  })
})

describe('appendWaypoint', () => {
  it('adds a timed waypoint to the end without mutating the original', () => {
    const next = appendWaypoint(mission, 'uas-1', p(0, 2), 10)
    expect(next.routes[0].waypoints).toHaveLength(3)
    expect(next.routes[0].waypoints[2].tSec).toBeGreaterThan(next.routes[0].waypoints[1].tSec)
    expect(mission.routes[0].waypoints).toHaveLength(2)
  })

  it('throws for an unknown route', () => {
    expect(() => appendWaypoint(mission, 'nope', p(0, 0), 10)).toThrow(/No route named nope/)
  })
})

describe('removeWaypoint', () => {
  it('removes by index and re-times the rest', () => {
    const next = removeWaypoint(mission, 'uas-1', 0, 10)
    expect(next.routes[0].waypoints).toEqual([{ ...p(0, 1), tSec: 0 }])
  })
})

describe('addRoute', () => {
  it('picks the next free uas-N name', () => {
    const { mission: next, assetId } = addRoute(mission)
    expect(assetId).toBe('uas-2')
    expect(next.routes.map((r) => r.assetId)).toEqual(['uas-1', 'uas-2'])
  })
})

describe('replaceRoute', () => {
  const fix = { assetId: 'uas-1', waypoints: retime([p(0, 0), p(0.5, 0.5), p(0, 1)], 10), launchDelaySec: 90 }

  it('swaps in the new route without mutating the original', () => {
    const next = replaceRoute(mission, fix)
    expect(next.routes[0]).toBe(fix)
    expect(next).not.toBe(mission)
    expect(mission.routes[0].waypoints).toHaveLength(2)
  })

  it('refuses an invalid route or an unknown drone', () => {
    expect(() => replaceRoute(mission, { ...fix, waypoints: fix.waypoints.slice(0, 1) })).toThrow(
      /Can't apply this route: uas-1: needs at least 2 waypoints/,
    )
    expect(() => replaceRoute(mission, { ...fix, launchDelaySec: -5 })).toThrow(/launch delay/)
    expect(() => replaceRoute(mission, { ...fix, assetId: 'ghost' })).toThrow(/No route named ghost/)
  })
})
