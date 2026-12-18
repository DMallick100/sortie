import { describe, expect, it } from 'vitest'
import type { Mission } from '../domain/mission'
import { deconflictFor, IDLE_DECONFLICT, type DeconflictState } from './useDeconflict'
import { isCurrentAnswer, trafficFor } from './useTraffic'
import { parseTrafficSnapshot } from './traffic'
import { TRAFFIC_JSON } from './fixtures'

const mission: Mission = { name: 'm', routes: [], keepOutZones: [] }

describe('deconflictFor', () => {
  const state: DeconflictState = { status: 'error', mission, report: null, error: 'boom' }

  it('keeps results for the mission they were checked on', () => {
    expect(deconflictFor(state, mission)).toBe(state)
  })

  it('hides results once a fix (or any edit) makes a new mission', () => {
    expect(deconflictFor(state, { ...mission })).toEqual(IDLE_DECONFLICT)
  })
})

describe('trafficFor', () => {
  const snapshot = parseTrafficSnapshot(TRAFFIC_JSON)
  const state = { snapshot, error: 'slow', key: 'box-a' }

  it('shows aircraft and errors for the box they were fetched for', () => {
    expect(trafficFor(state, 'box-a')).toEqual({ snapshot, error: 'slow' })
  })

  it('keeps the last aircraft while a new box loads, but not its error', () => {
    expect(trafficFor(state, 'box-b')).toEqual({ snapshot, error: null })
  })

  it('shows nothing when traffic is off or zoomed out too far', () => {
    expect(trafficFor(state, null)).toEqual({ snapshot: null, error: null })
  })
})

describe('isCurrentAnswer', () => {
  const snapshot = parseTrafficSnapshot(TRAFFIC_JSON)
  const live = new AbortController().signal

  it('accepts an answer for the box we asked about', () => {
    expect(isCurrentAnswer(snapshot, { ...TRAFFIC_JSON.bbox }, live)).toBe(true)
  })

  it('ignores an answer for a different box (the camera moved on)', () => {
    expect(isCurrentAnswer(snapshot, { ...TRAFFIC_JSON.bbox, lamax: 42 }, live)).toBe(false)
  })

  it('ignores a cancelled request', () => {
    const controller = new AbortController()
    controller.abort()
    expect(isCurrentAnswer(snapshot, { ...TRAFFIC_JSON.bbox }, controller.signal)).toBe(false)
  })
})
