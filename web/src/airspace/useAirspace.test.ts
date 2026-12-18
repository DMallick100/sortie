import { describe, expect, it } from 'vitest'
import type { Mission } from '../domain/mission'
import { deconflictFor, IDLE_DECONFLICT, type DeconflictState } from './useDeconflict'
import { trafficFor } from './useTraffic'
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
  const state = { snapshot, error: null, key: 'box-a' }

  it('shows aircraft for the box they were fetched for', () => {
    expect(trafficFor(state, 'box-a').snapshot).toBe(snapshot)
  })

  it('shows nothing when traffic is off or the box changed', () => {
    expect(trafficFor(state, null)).toEqual({ snapshot: null, error: null })
    expect(trafficFor(state, 'box-b')).toEqual({ snapshot: null, error: null })
  })
})
