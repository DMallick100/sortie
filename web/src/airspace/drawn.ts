/**
 * Which aircraft to draw: only those inside the current view, airborne only unless the operator
 * asks for parked ones too, at most MAX_DRAWN_AIRCRAFT, nearest to the middle of the view first.
 * Hundreds of labeled billboards slow the globe down and turn into an unreadable smear anyway,
 * and aircraft parked at a gate can't conflict with a drone (deconfliction skips them too).
 */
import type { Aircraft, BoundingBox } from './traffic'

export const MAX_DRAWN_AIRCRAFT = 300
const DEG_TO_RAD = Math.PI / 180

export interface DrawnAircraft {
  readonly shown: readonly Aircraft[]
  /** How many aircraft are in the view and eligible to draw, drawn or not ("showing 300 of `total`"). */
  readonly total: number
  /** Aircraft in the view that are on the ground and were left out ("+18 on ground hidden"). */
  readonly hiddenOnGround: number
  /** Whether on-ground aircraft were eligible (the "Show aircraft on the ground" box). */
  readonly includesOnGround: boolean
}

export interface DrawOptions {
  /** Draw aircraft reporting onGround too. Off by default: they're clutter around airports. */
  readonly includeOnGround?: boolean
  readonly cap?: number
}

export const NOTHING_DRAWN: DrawnAircraft = { shown: [], total: 0, hiddenOnGround: 0, includesOnGround: false }

export function aircraftToDraw(
  aircraft: readonly Aircraft[],
  view: BoundingBox | null,
  { includeOnGround = false, cap = MAX_DRAWN_AIRCRAFT }: DrawOptions = {},
): DrawnAircraft {
  if (view === null) return NOTHING_DRAWN
  const inView = aircraft.filter((a) => isInside(view, a))
  const eligible = includeOnGround ? inView : inView.filter((a) => !a.onGround)
  const hiddenOnGround = inView.length - eligible.length
  return {
    shown: nearestFirst(eligible, view, cap),
    total: eligible.length,
    hiddenOnGround,
    includesOnGround: includeOnGround,
  }
}

function nearestFirst(aircraft: readonly Aircraft[], view: BoundingBox, cap: number): readonly Aircraft[] {
  if (aircraft.length <= cap) return aircraft
  const centerLat = (view.lamin + view.lamax) / 2
  const centerLon = (view.lomin + view.lomax) / 2
  // Flat-earth distance is plenty for ranking within one view.
  const lonScale = Math.cos(centerLat * DEG_TO_RAD)
  const distance = (a: Aircraft) => Math.hypot(a.latDeg - centerLat, (a.lonDeg - centerLon) * lonScale)
  return [...aircraft].sort((a, b) => distance(a) - distance(b)).slice(0, cap)
}

function isInside(box: BoundingBox, a: Aircraft): boolean {
  return a.latDeg >= box.lamin && a.latDeg <= box.lamax && a.lonDeg >= box.lomin && a.lonDeg <= box.lomax
}
