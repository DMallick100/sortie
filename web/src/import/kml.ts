/**
 * Day 2: KML/KMZ import. YOU write this file; the spec is docs/day-02.md and
 * the tests in kml.test.ts define "done". Delete each `throw` as you implement it.
 */
import type { Mission } from '../domain/mission'

export const DEFAULT_CRUISE_SPEED_MPS = 15
export const DEFAULT_CEILING_M = 120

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

export function parseKml(_kmlText: string, _options: KmlImportOptions = {}): Mission {
  throw new Error('parseKml: not implemented yet (day 2)')
}

export function parseKmz(_data: Uint8Array, _options: KmlImportOptions = {}): Mission {
  throw new Error('parseKmz: not implemented yet (day 2)')
}
