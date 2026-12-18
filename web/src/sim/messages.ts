/**
 * Messages from the rehearsal server (sim/src/sortie/wire.py), validated at the boundary.
 * Nothing from the socket is trusted until parseServerMessage has checked its shape.
 */

import { asObject, list, num, oneOf, ServerMessageError, str, type Json } from './validate'

export { ServerMessageError } from './validate'

export const VEHICLE_STATUSES = [
  'waiting',
  'flying',
  'returning',
  'complete',
  'battery_depleted',
  'returned',
  'lost',
] as const
export type VehicleStatus = (typeof VEHICLE_STATUSES)[number]

export interface VehicleSnapshot {
  readonly assetId: string
  readonly latDeg: number
  readonly lonDeg: number
  readonly altM: number
  readonly headingDeg: number
  readonly speedMps: number
  readonly batteryFrac: number
  readonly status: VehicleStatus
}

export interface FrameMessage {
  readonly type: 'frame'
  readonly tSec: number
  readonly vehicles: readonly VehicleSnapshot[]
}

export interface VehicleSummary {
  readonly assetId: string
  readonly status: VehicleStatus
  readonly distanceFlownM: number
  readonly batteryFrac: number
}

export interface DoneMessage {
  readonly type: 'done'
  readonly tSec: number
  readonly summary: readonly VehicleSummary[]
}

export interface ErrorMessage {
  readonly type: 'error'
  readonly message: string
}

export type ServerMessage = FrameMessage | DoneMessage | ErrorMessage

/** Parses one WebSocket message. Throws ServerMessageError if it isn't a known, well-formed message. */
export function parseServerMessage(raw: string): ServerMessage {
  let data: unknown
  try {
    data = JSON.parse(raw)
  } catch {
    throw new ServerMessageError('Server sent something that is not JSON')
  }
  const obj = asObject(data, 'message')
  switch (obj.type) {
    case 'frame':
      return { type: 'frame', tSec: num(obj, 'tSec'), vehicles: list(obj, 'vehicles', vehicle) }
    case 'done':
      return { type: 'done', tSec: num(obj, 'tSec'), summary: list(obj, 'summary', summary) }
    case 'error':
      return { type: 'error', message: str(obj, 'message') }
    default:
      throw new ServerMessageError(`Unknown server message type: ${String(obj.type)}`)
  }
}

function vehicle(value: unknown): VehicleSnapshot {
  const obj = asObject(value, 'vehicle')
  return {
    assetId: str(obj, 'assetId'),
    latDeg: num(obj, 'latDeg'),
    lonDeg: num(obj, 'lonDeg'),
    altM: num(obj, 'altM'),
    headingDeg: num(obj, 'headingDeg'),
    speedMps: num(obj, 'speedMps'),
    batteryFrac: num(obj, 'batteryFrac'),
    status: status(obj),
  }
}

function summary(value: unknown): VehicleSummary {
  const obj = asObject(value, 'summary entry')
  return {
    assetId: str(obj, 'assetId'),
    status: status(obj),
    distanceFlownM: num(obj, 'distanceFlownM'),
    batteryFrac: num(obj, 'batteryFrac'),
  }
}

function status(obj: Json): VehicleStatus {
  return oneOf(obj, 'status', VEHICLE_STATUSES, 'vehicle status')
}
