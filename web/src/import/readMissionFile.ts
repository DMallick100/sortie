import type { Mission } from '../domain/mission'
import { KmlParseError, parseKml, parseKmz } from './kml'

/** Reads a user-chosen .kml or .kmz file into a Mission. */
export async function readMissionFile(file: File): Promise<Mission> {
  const lowerName = file.name.toLowerCase()
  if (lowerName.endsWith('.kmz')) return parseKmz(new Uint8Array(await file.arrayBuffer()))
  if (lowerName.endsWith('.kml')) return parseKml(await file.text())
  throw new KmlParseError(`${file.name}: only .kml and .kmz files can be imported`)
}
