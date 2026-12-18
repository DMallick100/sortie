/**
 * Which aircraft to draw: only those inside the current view, at most MAX_DRAWN_AIRCRAFT,
 * nearest to the middle of the view first. Hundreds of labeled billboards slow the globe down
 * and turn into an unreadable smear anyway.
 */
import type { Aircraft, BoundingBox } from './traffic'

export const MAX_DRAWN_AIRCRAFT = 300
const DEG_TO_RAD = Math.PI / 180

export interface DrawnAircraft {
  readonly shown: readonly Aircraft[]
  /** How many aircraft are in the view, drawn or not ("showing 300 of `total`"). */
  readonly total: number
}

export const NOTHING_DRAWN: DrawnAircraft = { shown: [], total: 0 }

export function aircraftToDraw(
  aircraft: readonly Aircraft[],
  view: BoundingBox | null,
  cap: number = MAX_DRAWN_AIRCRAFT,
): DrawnAircraft {
  if (view === null) return NOTHING_DRAWN
  const inView = aircraft.filter((a) => isInside(view, a))
  if (inView.length <= cap) return { shown: inView, total: inView.length }
  const centerLat = (view.lamin + view.lamax) / 2
  const centerLon = (view.lomin + view.lomax) / 2
  // Flat-earth distance is plenty for ranking within one view.
  const lonScale = Math.cos(centerLat * DEG_TO_RAD)
  const distance = (a: Aircraft) => Math.hypot(a.latDeg - centerLat, (a.lonDeg - centerLon) * lonScale)
  const nearestFirst = [...inView].sort((a, b) => distance(a) - distance(b))
  return { shown: nearestFirst.slice(0, cap), total: inView.length }
}

function isInside(box: BoundingBox, a: Aircraft): boolean {
  return a.latDeg >= box.lamin && a.latDeg <= box.lamax && a.lonDeg >= box.lomin && a.lonDeg <= box.lomax
}
