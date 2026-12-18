import { describe, expect, it } from 'vitest'
import { ServerMessageError } from '../sim/validate'
import { STATUS_MULTICAST, STATUS_OFF } from './fixtures'
import { describeCotOutput, parseCotStatus } from './status'

describe('parseCotStatus', () => {
  it('reads an off status', () => {
    expect(parseCotStatus(STATUS_OFF)).toEqual(STATUS_OFF)
  })

  it('reads a multicast status', () => {
    expect(parseCotStatus(STATUS_MULTICAST).transport).toBe('udp')
  })

  it('rejects an unknown transport', () => {
    expect(() => parseCotStatus({ ...STATUS_MULTICAST, transport: 'carrier-pigeon' })).toThrow(
      'Unknown CoT transport: carrier-pigeon',
    )
  })

  it('rejects an enabled status with no destination', () => {
    expect(() => parseCotStatus({ ...STATUS_MULTICAST, host: null })).toThrow(ServerMessageError)
  })

  it('rejects a non-object', () => {
    expect(() => parseCotStatus('on')).toThrow('Expected CoT status to be an object')
  })
})

describe('describeCotOutput', () => {
  it.each([
    [STATUS_OFF, 'Off'],
    [STATUS_MULTICAST, 'UDP multicast 239.2.3.1:6969'],
    [{ ...STATUS_MULTICAST, host: '127.0.0.1', multicast: false }, 'UDP 127.0.0.1:6969'],
    [{ ...STATUS_MULTICAST, transport: 'tcp', host: 'takserver.local', port: 8087, multicast: false }, 'TCP takserver.local:8087'],
  ])('describes %#', (raw, text) => {
    expect(describeCotOutput(parseCotStatus(raw))).toBe(text)
  })
})
