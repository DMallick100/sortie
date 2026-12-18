import { describe, expect, it } from 'vitest'
import type { Mission, Route } from '../domain/mission'
import { flyableMission, rehearseBlocker } from './flyable'

const wp = (tSec: number) => ({ latDeg: 40, lonDeg: -86, altM: 100, tSec })
const route = (assetId: string, count: number): Route => ({
  assetId,
  waypoints: Array.from({ length: count }, (_, i) => wp(i)),
})
const mission = (...routes: Route[]): Mission => ({ name: 'm', routes, keepOutZones: [] })

describe('flyableMission', () => {
  it('drops routes with fewer than 2 waypoints, leaving the original untouched', () => {
    const original = mission(route('a', 3), route('b', 1), route('c', 0))
    expect(flyableMission(original).routes.map((r) => r.assetId)).toEqual(['a'])
    expect(original.routes).toHaveLength(3)
  })
})

describe('rehearseBlocker', () => {
  it('explains why an empty or unfinished mission cannot be rehearsed', () => {
    expect(rehearseBlocker(mission())).toMatch(/at least 2 waypoints/)
    expect(rehearseBlocker(mission(route('a', 1)))).toMatch(/at least 2 waypoints/)
  })

  it('allows a mission with one flyable route', () => {
    expect(rehearseBlocker(mission(route('a', 1), route('b', 2)))).toBeNull()
  })
})
