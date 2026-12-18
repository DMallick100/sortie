/**
 * What to preview and how to describe a re-plan. Pure helpers for the Connect panel.
 */
import type { Mission } from '../domain/mission'
import { formatClock } from '../sim/format'
import type { FrameMessage } from '../sim/messages'
import type { Replan } from './ingest'

const METERS_PER_KM = 1000
const SECONDS_PER_MINUTE = 60
const FULL_BATTERY = 1

/** The drone fields POST /api/cot/preview takes. */
export interface PreviewVehicle {
  readonly assetId: string
  readonly latDeg: number
  readonly lonDeg: number
  readonly altM: number
  readonly headingDeg: number
  readonly speedMps: number
  readonly batteryFrac: number
}

/**
 * The selected drone as the rehearsal shows it right now, or parked at its launch point
 * (stopped, full battery) when no rehearsal is running. Null if it has no waypoints.
 */
export function previewVehicle(
  mission: Mission,
  assetId: string,
  frame: FrameMessage | null,
): PreviewVehicle | null {
  const live = frame?.vehicles.find((v) => v.assetId === assetId)
  if (live) {
    const { latDeg, lonDeg, altM, headingDeg, speedMps, batteryFrac } = live
    return { assetId, latDeg, lonDeg, altM, headingDeg, speedMps, batteryFrac }
  }
  const start = mission.routes.find((r) => r.assetId === assetId)?.waypoints[0]
  if (!start) return null
  return {
    assetId,
    latDeg: start.latDeg,
    lonDeg: start.lonDeg,
    altM: start.altM,
    headingDeg: 0,
    speedMps: 0,
    batteryFrac: FULL_BATTERY,
  }
}

/** "+1.96 km" or "+420 m". */
export function formatAddedDistance(meters: number): string {
  const sign = meters < 0 ? '−' : '+'
  const size = Math.abs(meters)
  return size >= METERS_PER_KM ? `${sign}${(size / METERS_PER_KM).toFixed(2)} km` : `${sign}${Math.round(size)} m`
}

/** "+2 min 10 s" or "+45 s". */
export function formatAddedTime(seconds: number): string {
  const sign = seconds < 0 ? '−' : '+'
  const total = Math.round(Math.abs(seconds))
  const minutes = Math.floor(total / SECONDS_PER_MINUTE)
  const rest = total % SECONDS_PER_MINUTE
  return minutes > 0 ? `${sign}${minutes} min ${rest} s` : `${sign}${rest} s`
}

/** One line for the panel: what changed, or why the task can't be flown. */
export function describeReplan(replan: Replan): string {
  if (!replan.feasible) return `Can't re-plan ${replan.assetId}: ${replan.reason ?? replan.outcome}`
  return (
    `Re-planned ${replan.assetId}: investigate point is waypoint ${replan.insertedIndex + 1} ` +
    `(${formatAddedDistance(replan.addedDistanceM)}, ${formatAddedTime(replan.addedTimeSec)}), ` +
    `finishes ${formatClock(replan.finishTSec)}`
  )
}

/** One element per line, for reading CoT on screen. Display only: never sent anywhere. */
export function formatXmlForDisplay(xml: string): string {
  return xml.replace(/>\s*</g, '>\n<')
}
