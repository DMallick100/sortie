import { formatClock } from '../sim/format'
import type { DrawnAircraft } from './drawn'
import type { Conflict } from './report'
import type { Aircraft, CreditUsage, TrafficSourceInfo } from './traffic'

const MS_PER_SECOND = 1000
const SECONDS_PER_MINUTE = 60
const ISO_TIME_START = 11
const ISO_TIME_END = 19
const ISO_DATE_END = 10

/** "SWA1483 · 11582 m", falling back to the ICAO24 address and "alt ?" when unknown. */
export function aircraftLabel(aircraft: Aircraft): string {
  const name = aircraft.callsign ?? aircraft.icao24
  const alt = aircraft.altM === null ? 'alt ?' : `${Math.round(aircraft.altM)} m`
  return `${name} · ${alt}`
}

/** Unix seconds as "02:23:56 UTC" (UTC, so every operator reads the same clock). */
export function formatUtcTime(unixSec: number): string {
  return `${new Date(unixSec * MS_PER_SECOND).toISOString().slice(ISO_TIME_START, ISO_TIME_END)} UTC`
}

/** "live · updated 02:23:56 UTC" or "recorded 2026-12-18 02:23 UTC (not live)". */
export function sourceSummary(info: TrafficSourceInfo): string {
  if (info.source === 'live') return `live · updated ${formatUtcTime(info.snapshotTimeSec)}`
  const captured = info.recordedAtSec ?? info.snapshotTimeSec
  const iso = new Date(captured * MS_PER_SECOND).toISOString()
  return `recorded ${iso.slice(0, ISO_DATE_END)} ${iso.slice(ISO_TIME_START, ISO_TIME_END - 3)} UTC (not live)`
}

/** Who the drone conflicts with, in words. */
export function conflictTitle(conflict: Conflict): string {
  switch (conflict.kind) {
    case 'zone':
      return `${conflict.assetId} enters ${conflict.other}`
    case 'drone':
      return `${conflict.assetId} too close to ${conflict.other}`
    case 'aircraft':
      return `${conflict.assetId} too close to aircraft ${conflict.other}`
  }
}

/** "T+04:01 to T+04:33" (or a single time). */
export function conflictWindow(conflict: Conflict): string {
  const start = formatClock(conflict.startTSec)
  const end = formatClock(conflict.endTSec)
  return start === end ? start : `${start} to ${end}`
}

/** The worst moment: separation for traffic and drones, entry point for zones. */
export function closestApproach(conflict: Conflict): string {
  const { closest } = conflict
  if (conflict.kind === 'zone') return `enters at ${Math.round(closest.altM)} m, ${formatClock(closest.tSec)}`
  const horizontal = Math.round(closest.horizontalM)
  const vertical = Math.round(closest.verticalM)
  return `closest ${horizontal} m apart, ${vertical} m vertically, at ${formatClock(closest.tSec)}`
}

/** "predicted 4 min past its last report", so the operator knows how far to trust it. */
export function predictionNote(conflict: Conflict): string | null {
  if (conflict.predictionAgeSec === null) return null
  const minutes = Math.round(conflict.predictionAgeSec / SECONDS_PER_MINUTE)
  return minutes < 1
    ? 'predicted under a minute past its last report'
    : `predicted ${minutes} min past its last report`
}

/**
 * "42 airborne (+18 on ground hidden)", "42 aircraft in view" when on-ground aircraft are shown,
 * and "showing 300 of 812 ..." when the draw cap applies.
 */
export function drawnSummary(drawn: DrawnAircraft): string {
  const noun = drawn.includesOnGround ? 'aircraft in view' : 'airborne'
  const count =
    drawn.shown.length < drawn.total ? `showing ${drawn.shown.length} of ${drawn.total}` : `${drawn.total}`
  const hidden = drawn.hiddenOnGround > 0 ? ` (+${drawn.hiddenOnGround} on ground hidden)` : ''
  return `${count} ${noun}${hidden}`
}

/** "~12 of 400 OpenSky credits used today (estimate) · OpenSky says 388 left". */
export function creditSummary(credits: CreditUsage): string {
  const used = `~${credits.usedTodayEstimate} of ${credits.dailyLimit} OpenSky credits used today (estimate)`
  return credits.remaining === null ? used : `${used} · OpenSky says ${credits.remaining} left`
}

/** "This view costs 3 credits per refresh, every 45 s." */
export function viewCostNote(credits: number, pollMs: number): string {
  const unit = credits === 1 ? 'credit' : 'credits'
  return `This view costs ${credits} ${unit} per refresh, every ${Math.round(pollMs / MS_PER_SECOND)} s.`
}
