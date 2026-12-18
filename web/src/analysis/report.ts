/**
 * The Monte Carlo report from POST /api/analyze (sim/src/sortie/report_wire.py), validated at
 * the boundary: nothing from the network is trusted until parseBatchReport has checked it.
 */
import { asObject, list, num, oneOf, ServerMessageError, str } from '../sim/validate'

export const PRESETS = ['nominal', 'contested', 'harsh'] as const
export type Preset = (typeof PRESETS)[number]

/** Same order as FailureCause in sim/src/sortie/montecarlo.py; also the chart and color order. */
export const FAILURE_CAUSES = ['lost', 'returned', 'battery', 'zone_violation', 'incomplete'] as const
export type FailureCause = (typeof FAILURE_CAUSES)[number]

export interface DroneRate {
  readonly assetId: string
  readonly completedRuns: number
  readonly completionRate: number
}

export interface CauseCount {
  readonly cause: FailureCause
  readonly count: number
}

export interface FailurePoint {
  readonly cause: FailureCause
  readonly assetId: string
  readonly latDeg: number
  readonly lonDeg: number
  readonly tSec: number
}

export interface BatchReport {
  readonly preset: Preset
  readonly runs: number
  readonly seed: number
  readonly successes: number
  readonly successRate: number
  readonly ci95: { readonly low: number; readonly high: number }
  readonly perDrone: readonly DroneRate[]
  readonly causeCounts: readonly CauseCount[]
  readonly failurePoints: readonly FailurePoint[]
  readonly meanFlightTimeSec: number
  readonly runtimeSec: number
}

/** Throws ServerMessageError if `data` isn't a well-formed report. */
export function parseBatchReport(data: unknown): BatchReport {
  const obj = asObject(data, 'report')
  const ci = asObject(obj.ci95, 'ci95')
  const report: BatchReport = {
    preset: oneOf(obj, 'preset', PRESETS),
    runs: num(obj, 'runs'),
    seed: num(obj, 'seed'),
    successes: num(obj, 'successes'),
    successRate: fraction(obj, 'successRate'),
    ci95: { low: fraction(ci, 'low'), high: fraction(ci, 'high') },
    perDrone: list(obj, 'perDrone', droneRate),
    causeCounts: list(obj, 'causeCounts', causeCount),
    failurePoints: list(obj, 'failurePoints', failurePoint),
    meanFlightTimeSec: num(obj, 'meanFlightTimeSec'),
    runtimeSec: num(obj, 'runtimeSec'),
  }
  if (report.runs < 1 || report.ci95.low > report.ci95.high) {
    throw new ServerMessageError('Report numbers are inconsistent')
  }
  return report
}

function fraction(obj: Readonly<Record<string, unknown>>, key: string): number {
  const value = num(obj, key)
  if (value < 0 || value > 1) throw new ServerMessageError(`Expected ${key} to be between 0 and 1`)
  return value
}

function droneRate(value: unknown): DroneRate {
  const obj = asObject(value, 'drone rate')
  return {
    assetId: str(obj, 'assetId'),
    completedRuns: num(obj, 'completedRuns'),
    completionRate: fraction(obj, 'completionRate'),
  }
}

function causeCount(value: unknown): CauseCount {
  const obj = asObject(value, 'cause count')
  return { cause: oneOf(obj, 'cause', FAILURE_CAUSES), count: num(obj, 'count') }
}

function failurePoint(value: unknown): FailurePoint {
  const obj = asObject(value, 'failure point')
  return {
    cause: oneOf(obj, 'cause', FAILURE_CAUSES),
    assetId: str(obj, 'assetId'),
    latDeg: num(obj, 'latDeg'),
    lonDeg: num(obj, 'lonDeg'),
    tSec: num(obj, 'tSec'),
  }
}
