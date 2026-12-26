import { describe, expect, it } from 'vitest'
import { aircraftToDraw, MAX_DRAWN_AIRCRAFT, NOTHING_DRAWN } from './drawn'
import type { Aircraft } from './traffic'

const VIEW = { lamin: 37, lomin: -122.5, lamax: 38, lomax: -121.5 }

function plane(icao24: string, latDeg: number, lonDeg: number, onGround = false): Aircraft {
  return {
    icao24,
    callsign: null,
    latDeg,
    lonDeg,
    altM: 1000,
    groundSpeedMps: 100,
    trackDeg: 90,
    verticalRateMps: 0,
    onGround,
    positionTimeSec: 0,
  }
}

describe('aircraftToDraw', () => {
  it('draws only aircraft inside the view', () => {
    const inside = plane('in', 37.5, -122)
    const drawn = aircraftToDraw([inside, plane('fl', 27.9, -82.5), plane('edge', 38.01, -122)], VIEW)
    expect(drawn).toEqual({ shown: [inside], total: 1, hiddenOnGround: 0, includesOnGround: false })
  })

  it('caps the count, nearest to the middle of the view first', () => {
    const far = plane('far', 37.05, -122.45)
    const near = plane('near', 37.5, -122)
    const mid = plane('mid', 37.7, -121.9)
    const drawn = aircraftToDraw([far, mid, near], VIEW, { cap: 2 })
    expect(drawn.shown.map((a) => a.icao24)).toEqual(['near', 'mid'])
    expect(drawn.total).toBe(3)
  })

  it('defaults to a cap of 300 and draws nothing without a view', () => {
    const many = Array.from({ length: 350 }, (_, i) => plane(`p${i}`, 37 + i / 400, -122))
    const drawn = aircraftToDraw(many, VIEW)
    expect(drawn.shown).toHaveLength(MAX_DRAWN_AIRCRAFT)
    expect(drawn.total).toBe(350)
    expect(aircraftToDraw(many, null)).toBe(NOTHING_DRAWN)
  })

  it('hides on-ground aircraft by default and counts the ones in view', () => {
    const airborne = plane('air', 37.5, -122)
    const parked = [plane('gate1', 37.6, -122.1, true), plane('gate2', 37.61, -122.1, true)]
    const parkedOutside = plane('far-gate', 27.9, -82.5, true)
    const drawn = aircraftToDraw([airborne, ...parked, parkedOutside], VIEW)
    expect(drawn).toEqual({ shown: [airborne], total: 1, hiddenOnGround: 2, includesOnGround: false })
  })

  it('draws on-ground aircraft when asked, hiding none', () => {
    const all = [plane('air', 37.5, -122), plane('gate', 37.6, -122.1, true)]
    const drawn = aircraftToDraw(all, VIEW, { includeOnGround: true })
    expect(drawn).toEqual({ shown: all, total: 2, hiddenOnGround: 0, includesOnGround: true })
  })

  it('applies the cap to airborne aircraft only, so parked ones never crowd them out', () => {
    const parkedAtCenter = Array.from({ length: 3 }, (_, i) => plane(`gate${i}`, 37.5, -122, true))
    const airborneEdge = [plane('a', 37.1, -122.4), plane('b', 37.9, -121.6)]
    const drawn = aircraftToDraw([...parkedAtCenter, ...airborneEdge], VIEW, { cap: 2 })
    expect(drawn.shown.map((a) => a.icao24)).toEqual(['a', 'b'])
    expect(drawn.hiddenOnGround).toBe(3)
  })
})
