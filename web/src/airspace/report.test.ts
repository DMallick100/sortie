import { describe, expect, it } from 'vitest'
import { DECONFLICT_JSON } from './fixtures'
import { fixesFor, parseDeconflictReport } from './report'

describe('parseDeconflictReport', () => {
  it('accepts a full report', () => {
    const report = parseDeconflictReport(DECONFLICT_JSON)
    expect(report.traffic).toMatchObject({ source: 'recorded', aircraftCount: 34 })
    expect(report.conflicts.map((c) => c.kind)).toEqual(['zone', 'drone', 'aircraft'])
    expect(report.resolutions[0].route.waypoints).toHaveLength(4)
    expect(report.resolutions[1].route.launchDelaySec).toBe(90)
  })

  it('accepts a check without traffic', () => {
    expect(parseDeconflictReport({ ...DECONFLICT_JSON, traffic: null }).traffic).toBeNull()
  })

  const resolution = DECONFLICT_JSON.resolutions[0]
  it.each([
    [{ ...DECONFLICT_JSON, conflicts: [{ ...DECONFLICT_JSON.conflicts[0], kind: 'bird' }] }, /Unknown conflict kind: bird/],
    [{ ...DECONFLICT_JSON, resolutions: [{ ...resolution, kinds: ['teleport'] }] }, /Unknown fix kind: teleport/],
    [{ ...DECONFLICT_JSON, resolutions: [{ ...resolution, route: { ...resolution.route, waypoints: [{}] } }] }, /latDeg/],
    [{ ...DECONFLICT_JSON, unresolved: [3] }, /unresolved ids to be strings/],
    [{ ...DECONFLICT_JSON, separation: null }, /separation to be an object/],
  ])('rejects %#', (data, message) => {
    expect(() => parseDeconflictReport(data)).toThrow(message)
  })
})

describe('fixesFor', () => {
  const report = parseDeconflictReport(DECONFLICT_JSON)

  it('offers the conflicted drone its own fixes', () => {
    expect(fixesFor(report, report.conflicts[0]).map((r) => r.assetId)).toEqual(['uas-1'])
    expect(fixesFor(report, report.conflicts[2]).map((r) => r.assetId)).toEqual(['route-2'])
  })

  it('offers fixes for either drone in a drone-drone conflict', () => {
    expect(fixesFor(report, report.conflicts[1]).map((r) => r.assetId)).toEqual(['uas-1', 'route-2'])
  })
})
