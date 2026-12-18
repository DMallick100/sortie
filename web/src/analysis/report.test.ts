import { describe, expect, it } from 'vitest'
import { ServerMessageError } from '../sim/validate'
import { REPORT_JSON } from './fixtures'
import { parseBatchReport } from './report'

describe('parseBatchReport', () => {
  it('accepts a well-formed report', () => {
    const report = parseBatchReport(REPORT_JSON)
    expect(report.successRate).toBe(0.72)
    expect(report.ci95).toEqual({ low: 0.6251, high: 0.7986 })
    expect(report.perDrone.map((d) => d.assetId)).toEqual(['uas-1', 'route-2'])
    expect(report.failurePoints[0].cause).toBe('returned')
  })

  it.each([
    ['not an object', [1, 2], /report to be an object/],
    ['an unknown preset', { ...REPORT_JSON, preset: 'apocalypse' }, /Unknown preset/],
    ['a rate above 1', { ...REPORT_JSON, successRate: 1.5 }, /between 0 and 1/],
    ['a missing interval', { ...REPORT_JSON, ci95: undefined }, /ci95 to be an object/],
    ['an inverted interval', { ...REPORT_JSON, ci95: { low: 0.9, high: 0.1 } }, /inconsistent/],
    ['zero runs', { ...REPORT_JSON, runs: 0 }, /inconsistent/],
    ['an unknown cause', { ...REPORT_JSON, causeCounts: [{ cause: 'gremlins', count: 1 }] }, /Unknown cause/],
    [
      'a point without coordinates',
      { ...REPORT_JSON, failurePoints: [{ cause: 'lost', assetId: 'a', tSec: 1 }] },
      /latDeg to be a number/,
    ],
    ['a non-list', { ...REPORT_JSON, perDrone: 'all of them' }, /perDrone to be a list/],
  ])('rejects %s', (_name, data, pattern) => {
    expect(() => parseBatchReport(data)).toThrow(ServerMessageError)
    expect(() => parseBatchReport(data)).toThrow(pattern)
  })
})
