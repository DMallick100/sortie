import { describe, expect, it } from 'vitest'
import { REPORT_JSON } from './fixtures'
import { causeBars, droneRuns, formatInterval, formatRate, formatSuccess } from './format'
import { parseBatchReport } from './report'

const report = parseBatchReport(REPORT_JSON)

describe('success formatting', () => {
  it('shows the rate with half the interval width', () => {
    // (0.7986 - 0.6251) / 2 = 0.087 -> 9%
    expect(formatSuccess(report)).toBe('72% ± 9%')
  })

  it('shows both interval ends, since Wilson intervals are not symmetric', () => {
    expect(formatInterval(report)).toBe('95% CI 63–80% · 72 of 100 runs')
  })

  it('shows the range instead of ± when the interval is lopsided at the edges', () => {
    const perfect = { ...report, successRate: 1, successes: 100, ci95: { low: 0.963, high: 1 } }
    expect(formatSuccess(perfect)).toBe('100% (96–100%)')
    const none = { ...report, successRate: 0, successes: 0, ci95: { low: 0, high: 0.037 } }
    expect(formatSuccess(none)).toBe('0% (0–4%)')
    const half = { ...report, successRate: 0.5, successes: 50, ci95: { low: 0.4038, high: 0.5962 } }
    expect(formatSuccess(half)).toBe('50% ± 10%')
    expect(formatRate(0.875)).toBe('88%')
  })
})

describe('causeBars', () => {
  it('scales bars to the longest and keeps the fixed cause order', () => {
    const bars = causeBars(report)
    expect(bars.map((b) => b.cause)).toEqual(['lost', 'returned', 'battery', 'zone_violation', 'incomplete'])
    expect(bars[1]).toMatchObject({ label: 'Returned (lost link)', count: 26, widthFrac: 1 })
    expect(bars[4].widthFrac).toBeCloseTo(5 / 26)
  })

  it('draws no bars when nothing failed', () => {
    const clean = { ...report, causeCounts: report.causeCounts.map((c) => ({ ...c, count: 0 })) }
    expect(causeBars(clean).every((b) => b.widthFrac === 0)).toBe(true)
  })

  it('counts drone-runs as runs times drones', () => {
    expect(droneRuns(report)).toBe(200)
  })
})
