/**
 * KML/KMZ import: turns a mapping file into Sortie's Mission format.
 * Spec: docs/day-02.md. Tests: kml.test.ts.
 */
import { strFromU8, unzipSync } from 'fflate'
import {
  haversineM,
  validateRoute,
  type KeepOutZone,
  type Mission,
  type Route,
  type Waypoint,
} from '../domain/mission'

export const DEFAULT_CRUISE_SPEED_MPS = 15
export const DEFAULT_CEILING_M = 120
const DEFAULT_MISSION_NAME = 'Imported mission'

export interface KmlImportOptions {
  /** Used to assign tSec to each waypoint, since KML carries no timing. */
  readonly cruiseSpeedMps?: number
  /** Keep-out zone ceiling when the KML doesn't give one. */
  readonly defaultCeilingM?: number
}

/** Thrown for anything that can't become a valid Mission. */
export class KmlParseError extends Error {
  constructor(message: string) {
    super(message)
    this.name = 'KmlParseError'
  }
}

/** One KML coordinate tuple. KML writes these as "lon,lat[,alt]". */
interface Coordinate {
  readonly lon: number
  readonly lat: number
  readonly alt: number
}

export function parseKml(kmlText: string, options: KmlImportOptions = {}): Mission {
  const doc = parseXml(kmlText)
  const placemarks = Array.from(doc.getElementsByTagName('Placemark'))

  const routes = placemarks
    .filter((pm) => firstDescendant(pm, 'LineString'))
    .map((pm, i) => toRoute(pm, i, options.cruiseSpeedMps ?? DEFAULT_CRUISE_SPEED_MPS))

  const keepOutZones = placemarks
    .filter((pm) => firstDescendant(pm, 'Polygon'))
    .map((pm, i) => toKeepOutZone(pm, i, options.defaultCeilingM ?? DEFAULT_CEILING_M))

  if (routes.length === 0 && keepOutZones.length === 0) {
    throw new KmlParseError('KML has no routes or zones (only LineString and Polygon are imported)')
  }

  const documentEl = firstDescendant(doc.documentElement, 'Document')
  const name = (documentEl && ownName(documentEl)) || DEFAULT_MISSION_NAME
  return { name, routes, keepOutZones }
}

export function parseKmz(data: Uint8Array, options: KmlImportOptions = {}): Mission {
  const files = unzip(data)
  const kmlPath = 'doc.kml' in files ? 'doc.kml' : Object.keys(files).find((p) => p.endsWith('.kml'))
  if (!kmlPath) throw new KmlParseError('KMZ contains no .kml file')
  return parseKml(strFromU8(files[kmlPath]), options)
}

// ---------- XML helpers ----------

function parseXml(text: string): Document {
  const doc = new DOMParser().parseFromString(text, 'application/xml')
  // DOMParser doesn't throw on bad XML; it returns a document holding a <parsererror>.
  if (doc.getElementsByTagName('parsererror').length > 0) {
    throw new KmlParseError('File is not valid XML')
  }
  return doc
}

function firstDescendant(el: Element, tag: string): Element | undefined {
  return el.getElementsByTagName(tag)[0]
}

/** The element's OWN <name>, not one belonging to a nested child. */
function ownName(el: Element): string {
  const nameEl = Array.from(el.children).find((child) => child.tagName === 'name')
  return nameEl?.textContent?.trim() ?? ''
}

function parseCoordinates(el: Element, context: string): Coordinate[] {
  const text = firstDescendant(el, 'coordinates')?.textContent ?? ''
  return text
    .trim()
    .split(/\s+/)
    .filter((tuple) => tuple.length > 0)
    .map((tuple) => {
      const [lon, lat, alt = 0] = tuple.split(',').map(Number)
      if ([lon, lat, alt].some((n) => Number.isNaN(n))) {
        throw new KmlParseError(`${context}: bad coordinate "${tuple}"`)
      }
      return { lon, lat, alt }
    })
}

// ---------- Routes ----------

function toRoute(placemark: Element, index: number, cruiseSpeedMps: number): Route {
  const assetId = ownName(placemark) || `route-${index + 1}`
  const coords = parseCoordinates(firstDescendant(placemark, 'LineString')!, assetId)
  const route: Route = { assetId, waypoints: timeWaypoints(coords, cruiseSpeedMps) }

  const problems = validateRoute(route)
  if (problems.length > 0) throw new KmlParseError(problems.join('; '))
  return route
}

/** KML has no timing, so each waypoint's tSec = distance flown so far / cruise speed. */
function timeWaypoints(coords: readonly Coordinate[], cruiseSpeedMps: number): Waypoint[] {
  return coords.reduce<Waypoint[]>((waypoints, c) => {
    const position = { latDeg: c.lat, lonDeg: c.lon, altM: c.alt }
    const previous = waypoints.at(-1)
    const tSec = previous
      ? previous.tSec + haversineM(previous, { ...position, tSec: 0 }) / cruiseSpeedMps
      : 0
    return [...waypoints, { ...position, tSec }]
  }, [])
}

// ---------- Keep-out zones ----------

function toKeepOutZone(placemark: Element, index: number, defaultCeilingM: number): KeepOutZone {
  const id = ownName(placemark) || `zone-${index + 1}`
  const polygon = firstDescendant(placemark, 'Polygon')!
  const ring = firstDescendant(polygon, 'outerBoundaryIs') ?? polygon
  const coords = withoutClosingPoint(parseCoordinates(ring, id))

  return {
    id,
    polygon: coords.map((c) => [c.lat, c.lon] as const),
    floorM: extendedNumber(placemark, 'floorM') ?? 0,
    ceilingM: extendedNumber(placemark, 'ceilingM') ?? defaultCeilingM,
  }
}

/** KML rings repeat the first point at the end to close the shape; we don't. */
function withoutClosingPoint(coords: Coordinate[]): Coordinate[] {
  const first = coords[0]
  const last = coords.at(-1)
  const isClosed = coords.length > 1 && first.lat === last!.lat && first.lon === last!.lon
  return isClosed ? coords.slice(0, -1) : coords
}

/** Reads <ExtendedData><Data name="key"><value>N</value></Data></ExtendedData>. */
function extendedNumber(placemark: Element, key: string): number | undefined {
  const dataEl = Array.from(placemark.getElementsByTagName('Data')).find(
    (d) => d.getAttribute('name') === key,
  )
  if (!dataEl) return undefined
  const value = Number(dataEl.textContent?.trim())
  if (Number.isNaN(value)) throw new KmlParseError(`${ownName(placemark)}: ${key} is not a number`)
  return value
}

// ---------- KMZ ----------

function unzip(data: Uint8Array): Record<string, Uint8Array> {
  try {
    return unzipSync(data)
  } catch {
    throw new KmlParseError('File is not a valid KMZ (zip) archive')
  }
}
