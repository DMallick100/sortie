import type { BatchReport, FailureCause, Preset } from './report'

const PERCENT = 100

/** "± x" is only honest when the interval reaches about equally far on both sides. */
const MAX_LOPSIDED_POINTS = 1

const percent = (fraction: number): number => Math.round(fraction * PERCENT)

/**
 * "72% ± 9%": the success rate and half the width of its 95% interval. Near 0% or 100% the
 * Wilson interval is lopsided (0 of 100 gives 0–4%, not ±2%), so it shows "0% (0–4%)" instead.
 */
export function formatSuccess(report: BatchReport): string {
  const rate = percent(report.successRate)
  const low = percent(report.ci95.low)
  const high = percent(report.ci95.high)
  if (Math.abs(rate - low - (high - rate)) > MAX_LOPSIDED_POINTS) return `${rate}% (${low}–${high}%)`
  const halfWidth = (report.ci95.high - report.ci95.low) / 2
  return `${rate}% ± ${percent(halfWidth)}%`
}

/** "95% CI 63–80% · 72 of 100 runs". The Wilson interval isn't symmetric, so show both ends. */
export function formatInterval(report: BatchReport): string {
  const { low, high } = report.ci95
  return `95% CI ${percent(low)}–${percent(high)}% · ${report.successes} of ${report.runs} runs`
}

export function formatRate(fraction: number): string {
  return `${percent(fraction)}%`
}

export const CAUSE_LABELS: Readonly<Record<FailureCause, string>> = {
  lost: 'Lost (attrition)',
  returned: 'Returned (lost link)',
  battery: 'Battery depleted',
  zone_violation: 'Zone violation',
  incomplete: 'Incomplete route',
}

export const PRESET_LABELS: Readonly<Record<Preset, string>> = {
  nominal: 'Nominal (no failures)',
  contested: 'Contested (GPS + comms loss)',
  harsh: 'Harsh (contested + wind + attrition)',
}

export interface CauseBar {
  readonly cause: FailureCause
  readonly label: string
  readonly count: number
  /** Bar length as a fraction of the longest bar (0 when nothing failed). */
  readonly widthFrac: number
}

/** Rows for the failure-cause chart, in the report's fixed cause order. */
export function causeBars(report: BatchReport): readonly CauseBar[] {
  const longest = Math.max(0, ...report.causeCounts.map((c) => c.count))
  return report.causeCounts.map(({ cause, count }) => ({
    cause,
    label: CAUSE_LABELS[cause],
    count,
    widthFrac: longest > 0 ? count / longest : 0,
  }))
}

/** Total drone-runs: every drone, every run. The denominator for the cause counts. */
export function droneRuns(report: BatchReport): number {
  return report.runs * report.perDrone.length
}
