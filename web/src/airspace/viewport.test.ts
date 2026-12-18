import { describe, expect, it } from 'vitest'
import {
  boxArea,
  creditCost,
  MAX_FETCH_AREA_SQ_DEG,
  pollIntervalMs,
  quantizeBox,
  sameBox,
  TRAFFIC_POLL_MS,
  trafficViewFor,
  viewBox,
} from './viewport'

const SAN_JOSE = { west: -122.2, south: 37.1, east: -121.6, north: 37.6 }

describe('creditCost', () => {
  it.each([
    [0.25, 1],
    [25, 1],
    [25.01, 2],
    [100, 2],
    [100.5, 3],
    [400, 3],
    [400.01, 4],
    [64_800, 4],
  ])('a %s sq° box costs %s credit(s)', (area, credits) => {
    expect(creditCost(area)).toBe(credits)
  })
})

describe('viewBox', () => {
  it('passes an ordinary view straight through', () => {
    expect(viewBox(SAN_JOSE)).toEqual({ lamin: 37.1, lomin: -122.2, lamax: 37.6, lomax: -121.6 })
  })

  it('keeps the larger side of a view across the 180th meridian', () => {
    // Fiji: 175°E to 178°W. 5° east of the line, 2° west of it.
    expect(viewBox({ west: 175, south: -20, east: -178, north: -15 })).toEqual({
      lamin: -20,
      lomin: 175,
      lamax: -15,
      lomax: 180,
    })
    expect(viewBox({ west: 179, south: 50, east: -170, north: 55 })).toEqual({
      lamin: 50,
      lomin: -180,
      lamax: 55,
      lomax: -170,
    })
  })
})

describe('quantizeBox', () => {
  it('widens outward to the 0.5° grid, so small pans give the same box', () => {
    const box = quantizeBox(viewBox(SAN_JOSE))
    expect(box).toEqual({ lamin: 37, lomin: -122.5, lamax: 38, lomax: -121.5 })
    const panned = quantizeBox(viewBox({ west: -122.1, south: 37.2, east: -121.55, north: 37.7 }))
    expect(sameBox(box, panned)).toBe(true)
  })

  it('never leaves the globe', () => {
    expect(quantizeBox({ lamin: -89.9, lomin: -179.9, lamax: 89.9, lomax: 179.9 })).toEqual({
      lamin: -90,
      lomin: -180,
      lamax: 90,
      lomax: 180,
    })
  })
})

describe('trafficViewFor', () => {
  it('fetches a city view as a 1-credit grid box', () => {
    const view = trafficViewFor(SAN_JOSE)
    expect(view).toMatchObject({ kind: 'ok', credits: 1 })
    if (view.kind !== 'ok') throw new Error('expected ok')
    expect(view.request).toEqual({ lamin: 37, lomin: -122.5, lamax: 38, lomax: -121.5 })
    expect(view.view.lamin).toBe(37.1)
  })

  it('allows views up to the limit and asks to zoom in past it', () => {
    const atLimit = trafficViewFor({ west: -90, south: 20, east: -70, north: 40 })
    expect(atLimit).toMatchObject({ kind: 'ok', credits: 3 })
    if (atLimit.kind === 'ok') expect(boxArea(atLimit.request)).toBe(MAX_FETCH_AREA_SQ_DEG)
    const justOver = trafficViewFor({ west: -90, south: 20, east: -69.9, north: 40 })
    expect(justOver).toEqual({ kind: 'too-wide', areaSqDeg: 410 })
    expect(trafficViewFor({ west: -180, south: -90, east: 180, north: 90 }).kind).toBe('too-wide')
  })

  it('has nothing to fetch when the camera sees no ground', () => {
    expect(trafficViewFor(null)).toEqual({ kind: 'no-view' })
    expect(trafficViewFor({ west: 1, south: 5, east: 2, north: 5 })).toEqual({ kind: 'no-view' })
    expect(trafficViewFor({ west: Number.NaN, south: 0, east: 1, north: 1 })).toEqual({ kind: 'no-view' })
  })

  it('handles a view across the 180th meridian without a crossing box', () => {
    const view = trafficViewFor({ west: 175.2, south: -18.4, east: -178.7, north: -16.2 })
    if (view.kind !== 'ok') throw new Error('expected ok')
    expect(view.request).toEqual({ lamin: -18.5, lomin: 175, lamax: -16, lomax: 180 })
    expect(view.request.lomin).toBeLessThan(view.request.lomax)
  })
})

describe('pollIntervalMs', () => {
  it('slows polling for pricier boxes so credits per minute stay flat', () => {
    expect(pollIntervalMs(1)).toBe(TRAFFIC_POLL_MS)
    expect(pollIntervalMs(3)).toBe(3 * TRAFFIC_POLL_MS)
  })
})
