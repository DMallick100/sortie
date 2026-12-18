import { describe, expect, it } from 'vitest'
import { parseServerMessage, ServerMessageError } from './messages'

const vehicle = {
  assetId: 'uas-1',
  latDeg: 40.41,
  lonDeg: -86.93,
  altM: 120,
  headingDeg: 45,
  speedMps: 15,
  batteryFrac: 0.9,
  status: 'flying',
}

const json = (value: unknown) => JSON.stringify(value)

describe('parseServerMessage', () => {
  it('parses a frame', () => {
    const message = parseServerMessage(json({ type: 'frame', tSec: 12.5, vehicles: [vehicle] }))
    expect(message).toEqual({ type: 'frame', tSec: 12.5, vehicles: [vehicle] })
  })

  it('parses a drone still waiting for its launch delay', () => {
    const waiting = { ...vehicle, status: 'waiting' }
    const message = parseServerMessage(json({ type: 'frame', tSec: 0, vehicles: [waiting] }))
    expect(message).toEqual({ type: 'frame', tSec: 0, vehicles: [waiting] })
  })

  it('parses done with its summary', () => {
    const entry = { assetId: 'uas-1', status: 'complete', distanceFlownM: 4200, batteryFrac: 0.6 }
    const message = parseServerMessage(json({ type: 'done', tSec: 300, summary: [entry] }))
    expect(message).toEqual({ type: 'done', tSec: 300, summary: [entry] })
  })

  it.each(['returning', 'returned', 'lost'])('accepts the failure status %s', (status) => {
    const message = parseServerMessage(json({ type: 'frame', tSec: 1, vehicles: [{ ...vehicle, status }] }))
    expect(message.type === 'frame' && message.vehicles[0].status).toBe(status)
  })

  it('parses an error', () => {
    expect(parseServerMessage(json({ type: 'error', message: 'bad mission' }))).toEqual({
      type: 'error',
      message: 'bad mission',
    })
  })

  it('drops unknown extra fields', () => {
    const message = parseServerMessage(json({ type: 'error', message: 'x', extra: 1 }))
    expect(message).toEqual({ type: 'error', message: 'x' })
  })

  it.each([
    ['not JSON', 'nope', /not JSON/],
    ['an array', '[]', /object/],
    ['null', 'null', /object/],
    ['an unknown type', json({ type: 'hello' }), /Unknown server message type/],
    ['a frame without vehicles', json({ type: 'frame', tSec: 1 }), /vehicles to be a list/],
    ['a string tSec', json({ type: 'frame', tSec: '1', vehicles: [] }), /tSec to be a number/],
    ['an error without message', json({ type: 'error' }), /message to be a string/],
    [
      'a vehicle with a bad status',
      json({ type: 'frame', tSec: 1, vehicles: [{ ...vehicle, status: 'exploded' }] }),
      /Unknown vehicle status/,
    ],
    [
      'a vehicle missing latDeg',
      json({ type: 'frame', tSec: 1, vehicles: [{ ...vehicle, latDeg: undefined }] }),
      /latDeg to be a number/,
    ],
    ['a non-object vehicle', json({ type: 'frame', tSec: 1, vehicles: [3] }), /vehicle to be an object/],
  ])('throws ServerMessageError for %s', (_name, raw, pattern) => {
    expect(() => parseServerMessage(raw)).toThrow(ServerMessageError)
    expect(() => parseServerMessage(raw)).toThrow(pattern)
  })
})
