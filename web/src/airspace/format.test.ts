import { describe, expect, it } from 'vitest'
import { DECONFLICT_JSON, TRAFFIC_JSON } from './fixtures'
import {
  aircraftLabel,
  closestApproach,
  conflictTitle,
  conflictWindow,
  formatUtcTime,
  predictionNote,
  sourceSummary,
} from './format'
import { parseDeconflictReport } from './report'
import { parseTrafficSnapshot } from './traffic'

const [airliner, unknown] = parseTrafficSnapshot(TRAFFIC_JSON).aircraft
const [zone, drone, plane] = parseDeconflictReport(DECONFLICT_JSON).conflicts

describe('aircraft and source labels', () => {
  it('labels aircraft with callsign and altitude, or fallbacks', () => {
    expect(aircraftLabel(airliner)).toBe('SWA1483 · 11582 m')
    expect(aircraftLabel(unknown)).toBe('a1b2c3 · alt ?')
  })

  it('formats UTC times and says plainly when data is not live', () => {
    expect(formatUtcTime(1797560636)).toBe('02:23:56 UTC')
    expect(sourceSummary({ source: 'live', snapshotTimeSec: 1797560636, recordedAtSec: null, notice: null })).toBe(
      'live · updated 02:23:56 UTC',
    )
    expect(sourceSummary({ source: 'recorded', snapshotTimeSec: 1797561032, recordedAtSec: 1797560636, notice: null })).toBe(
      'recorded 2026-12-18 02:23 UTC (not live)',
    )
  })
})

describe('conflict text', () => {
  it('says who, when, and how close', () => {
    expect(conflictTitle(zone)).toBe('uas-1 enters stadium-tfr')
    expect(conflictTitle(drone)).toBe('uas-1 too close to route-2')
    expect(conflictTitle(plane)).toBe('route-2 too close to aircraft N123')
    expect(conflictWindow(zone)).toBe('T+04:01 to T+04:33')
    expect(conflictWindow(plane)).toBe('T+00:30')
    expect(closestApproach(zone)).toBe('enters at 150 m, T+04:01')
    expect(closestApproach(drone)).toBe('closest 80 m apart, 12 m vertically, at T+01:01')
  })

  it('notes how far ahead an aircraft prediction reaches', () => {
    expect(predictionNote(zone)).toBeNull()
    expect(predictionNote(plane)).toBe('predicted 4 min past its last report')
    expect(predictionNote({ ...plane, predictionAgeSec: 20 })).toBe('predicted under a minute past its last report')
  })
})
