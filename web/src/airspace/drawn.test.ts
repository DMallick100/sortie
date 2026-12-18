import { describe, expect, it } from 'vitest'
import { aircraftToDraw, MAX_DRAWN_AIRCRAFT, NOTHING_DRAWN } from './drawn'
import type { Aircraft } from './traffic'

const VIEW = { lamin: 37, lomin: -122.5, lamax: 38, lomax: -121.5 }

function plane(icao24: string, latDeg: number, lonDeg: number): Aircraft {
  return {
    icao24,
    callsign: null,
    latDeg,
    lonDeg,
    altM: 1000,
    groundSpeedMps: 100,
    trackDeg: 90,
    verticalRateMps: 0,
    onGround: false,
    positionTimeSec: 0,
  }
}

describe('aircraftToDraw', () => {
  it('draws only aircraft inside the view', () => {
    const inside = plane('in', 37.5, -122)
    const drawn = aircraftToDraw([inside, plane('fl', 27.9, -82.5), plane('edge', 38.01, -122)], VIEW)
    expect(drawn).toEqual({ shown: [inside], total: 1 })
  })

  it('caps the count, nearest to the middle of the view first', () => {
    const far = plane('far', 37.05, -122.45)
    const near = plane('near', 37.5, -122)
    const mid = plane('mid', 37.7, -121.9)
    const drawn = aircraftToDraw([far, mid, near], VIEW, 2)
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
})
