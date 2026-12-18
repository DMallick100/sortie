/**
 * Which traffic to ask for, from what the camera can see. Pure functions, no Cesium.
 *
 * The map reports its view rectangle (or null when the camera looks at sky or the globe is off
 * screen). We widen it to a 0.5° grid, so small pans ask for the same box and hit the server's
 * 10 s cache, and refuse anything over MAX_FETCH_AREA_SQ_DEG: OpenSky charges by box area.
 */
import type { BoundingBox } from './traffic'

/** Boxes are widened outward to multiples of this, so nearby views share one request. */
export const VIEW_GRID_DEG = 0.5
/** About a few US states. Costs 3 anonymous credits a request; bigger views ask to zoom in. */
export const MAX_FETCH_AREA_SQ_DEG = 400
/** OpenSky refreshes every 10 s; one 1-credit box every 15 s spares the daily credits. */
export const TRAFFIC_POLL_MS = 15_000
/** OpenSky's anonymous credit cost by box area (same as sim/src/sortie/credits.py). */
export const CREDIT_TIERS: readonly (readonly [maxAreaSqDeg: number, credits: number])[] = [
  [25, 1],
  [100, 2],
  [400, 3],
]
export const MAX_CREDITS = 4
const MAX_LAT_DEG = 90
const MAX_LON_DEG = 180

/** What the camera sees, in degrees. `west > east` means the view crosses the 180th meridian. */
export interface ViewRect {
  readonly west: number
  readonly south: number
  readonly east: number
  readonly north: number
}

export type TrafficView =
  /** The camera sees no ground (sky, horizon, or the globe is off screen). */
  | { readonly kind: 'no-view' }
  /** Too big to fetch cheaply; the user should zoom in. */
  | { readonly kind: 'too-wide'; readonly areaSqDeg: number }
  /** `view` is what's visible (for drawing); `request` is the grid box we ask the server for. */
  | { readonly kind: 'ok'; readonly view: BoundingBox; readonly request: BoundingBox; readonly credits: number }

/** Credits one OpenSky request for a box of this area costs. */
export function creditCost(areaSqDeg: number): number {
  return CREDIT_TIERS.find(([maxArea]) => areaSqDeg <= maxArea)?.[1] ?? MAX_CREDITS
}

/** Latitude range × longitude range, as OpenSky measures it. */
export function boxArea(box: BoundingBox): number {
  return (box.lamax - box.lamin) * (box.lomax - box.lomin)
}

/** Polling slows down as boxes get pricier, so credits per minute stay what a 1-credit box costs. */
export function pollIntervalMs(credits: number): number {
  return TRAFFIC_POLL_MS * credits
}

/**
 * The view as a box that doesn't cross the 180th meridian. If it does cross, keep the larger
 * side (OpenSky can't take one box across it, and two requests would cost double).
 */
export function viewBox(rect: ViewRect): BoundingBox {
  const lamin = Math.max(-MAX_LAT_DEG, rect.south)
  const lamax = Math.min(MAX_LAT_DEG, rect.north)
  if (rect.west <= rect.east) return { lamin, lomin: rect.west, lamax, lomax: rect.east }
  const eastSideWidth = MAX_LON_DEG - rect.west
  const westSideWidth = rect.east + MAX_LON_DEG
  return eastSideWidth >= westSideWidth
    ? { lamin, lomin: rect.west, lamax, lomax: MAX_LON_DEG }
    : { lamin, lomin: -MAX_LON_DEG, lamax, lomax: rect.east }
}

/** Widens the box outward to multiples of `gridDeg` (never shrinks it), clamped to the globe. */
export function quantizeBox(box: BoundingBox, gridDeg: number = VIEW_GRID_DEG): BoundingBox {
  const down = (value: number) => Math.floor(value / gridDeg) * gridDeg
  const up = (value: number) => Math.ceil(value / gridDeg) * gridDeg
  return {
    lamin: Math.max(-MAX_LAT_DEG, down(box.lamin)),
    lomin: Math.max(-MAX_LON_DEG, down(box.lomin)),
    lamax: Math.min(MAX_LAT_DEG, up(box.lamax)),
    lomax: Math.min(MAX_LON_DEG, up(box.lomax)),
  }
}

/** What traffic, if any, to fetch for this view rectangle. */
export function trafficViewFor(rect: ViewRect | null): TrafficView {
  if (rect === null || !isUsable(rect)) return { kind: 'no-view' }
  const view = viewBox(rect)
  const request = quantizeBox(view)
  const areaSqDeg = boxArea(request)
  if (areaSqDeg > MAX_FETCH_AREA_SQ_DEG) return { kind: 'too-wide', areaSqDeg }
  return { kind: 'ok', view, request, credits: creditCost(areaSqDeg) }
}

export function sameBox(a: BoundingBox, b: BoundingBox): boolean {
  return a.lamin === b.lamin && a.lomin === b.lomin && a.lamax === b.lamax && a.lomax === b.lomax
}

function isUsable(rect: ViewRect): boolean {
  const values = [rect.west, rect.south, rect.east, rect.north]
  return values.every(Number.isFinite) && rect.south < rect.north && rect.west !== rect.east
}
