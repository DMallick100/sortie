// @vitest-environment jsdom
// jsdom gives tests the same DOMParser the browser has.
import { strToU8, zipSync } from 'fflate'
import { describe, expect, it } from 'vitest'
import { haversineM } from '../domain/mission'
import { DEFAULT_CEILING_M, KmlParseError, parseKml, parseKmz } from './kml'
import SAMPLE from './fixtures/sample-mission.kml?raw'


const kml = (body: string) =>
  `<?xml version="1.0"?><kml xmlns="http://www.opengis.net/kml/2.2"><Document>${body}</Document></kml>`
const line = (name: string, coords: string) =>
  `<Placemark>${name ? `<name>${name}</name>` : ''}<LineString><coordinates>${coords}</coordinates></LineString></Placemark>`

describe('parseKml: routes', () => {
  it('turns each LineString placemark into a route, including ones inside folders', () => {
    const mission = parseKml(SAMPLE)
    expect(mission.routes.map((r) => r.assetId)).toEqual(['uas-1', 'route-2'])
  })

  it('gives imported routes no launch delay (KML has none; the sim treats missing as 0)', () => {
    expect(parseKml(SAMPLE).routes.every((r) => r.launchDelaySec === undefined)).toBe(true)
  })

  it('reads coordinates as lon,lat,alt (KML puts longitude FIRST)', () => {
    const [first] = parseKml(SAMPLE).routes[0].waypoints
    expect(first.latDeg).toBeCloseTo(40.4123, 6)
    expect(first.lonDeg).toBeCloseTo(-86.9369, 6)
    expect(first.altM).toBe(120)
  })

  it('defaults missing altitude to 0', () => {
    const route = parseKml(SAMPLE).routes[1]
    expect(route.waypoints.map((w) => w.altM)).toEqual([0, 0])
  })

  it('assigns tSec from cumulative distance at the cruise speed', () => {
    const route = parseKml(SAMPLE, { cruiseSpeedMps: 10 }).routes[0]
    const [a, b, c] = route.waypoints
    expect(a.tSec).toBe(0)
    expect(b.tSec).toBeCloseTo(haversineM(a, b) / 10, 6)
    expect(c.tSec).toBeCloseTo((haversineM(a, b) + haversineM(b, c)) / 10, 6)
  })

  it('tolerates messy whitespace and newlines between tuples', () => {
    const mission = parseKml(kml(line('x', '\n\t -86.9,40.4,10 \n\n  -86.8,40.5,20\t')))
    expect(mission.routes[0].waypoints).toHaveLength(2)
  })
})

describe('parseKml: keep-out zones', () => {
  it('turns Polygon placemarks into zones as [lat, lon] pairs without the closing duplicate', () => {
    const [zone] = parseKml(SAMPLE).keepOutZones
    expect(zone.id).toBe('stadium-tfr')
    expect(zone.polygon).toHaveLength(4)
    expect(zone.polygon[0][0]).toBeCloseTo(40.433, 6)
    expect(zone.polygon[0][1]).toBeCloseTo(-86.92, 6)
  })

  it('reads floor and ceiling from ExtendedData', () => {
    const [zone] = parseKml(SAMPLE).keepOutZones
    expect(zone.floorM).toBe(0)
    expect(zone.ceilingM).toBe(900)
  })

  it('falls back to floor 0 and the default ceiling, and names unnamed zones zone-N', () => {
    const poly = `<Placemark><Polygon><outerBoundaryIs><LinearRing><coordinates>
      0,0 1,0 1,1 0,0</coordinates></LinearRing></outerBoundaryIs></Polygon></Placemark>`
    const [zone] = parseKml(kml(poly)).keepOutZones
    expect(zone).toMatchObject({ id: 'zone-1', floorM: 0, ceilingM: DEFAULT_CEILING_M })
    expect(zone.polygon).toHaveLength(3)
  })
})

describe('parseKml: mission and errors', () => {
  it('uses the Document name, or "Imported mission" when there is none', () => {
    expect(parseKml(SAMPLE).name).toBe('KLAF survey')
    expect(parseKml(kml(line('a', '0,0 1,1'))).name).toBe('Imported mission')
  })

  it('ignores Point placemarks', () => {
    const mission = parseKml(SAMPLE)
    expect(mission.routes).toHaveLength(2)
    expect(mission.keepOutZones).toHaveLength(1)
  })

  it('throws KmlParseError on malformed XML', () => {
    expect(() => parseKml('<kml><Document>')).toThrow(KmlParseError)
  })

  it('throws KmlParseError when there are no routes or zones', () => {
    expect(() => parseKml(kml('<Placemark><Point><coordinates>0,0</coordinates></Point></Placemark>'))).toThrow(
      /no routes or zones/,
    )
  })

  it('throws KmlParseError naming the problem when a route is invalid', () => {
    expect(() => parseKml(kml(line('solo', '0,0')))).toThrow(/solo: needs at least 2 waypoints/)
    expect(() => parseKml(kml(line('bad', '0,0 0,95')))).toThrow(/latitude out of range/)
  })

  it('throws KmlParseError on a non-numeric coordinate', () => {
    expect(() => parseKml(kml(line('nan', '0,0 abc,1')))).toThrow(KmlParseError)
  })
})

describe('parseKmz', () => {
  it('reads doc.kml from the zip', () => {
    const kmz = zipSync({ 'doc.kml': strToU8(SAMPLE), 'files/icon.png': new Uint8Array([1, 2]) })
    expect(parseKmz(kmz).name).toBe('KLAF survey')
  })

  it('falls back to the first .kml file when there is no doc.kml', () => {
    const kmz = zipSync({ 'mission.kml': strToU8(SAMPLE) })
    expect(parseKmz(kmz).routes).toHaveLength(2)
  })

  it('throws KmlParseError when the zip has no .kml or is not a zip', () => {
    expect(() => parseKmz(zipSync({ 'readme.txt': strToU8('hi') }))).toThrow(KmlParseError)
    expect(() => parseKmz(strToU8('not a zip'))).toThrow(KmlParseError)
  })
})
