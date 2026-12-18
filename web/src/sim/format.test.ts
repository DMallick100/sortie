import { describe, expect, it } from 'vitest'
import { formatBattery, formatClock } from './format'

describe('formatClock', () => {
  it.each([
    [0, 'T+00:00'],
    [59.9, 'T+00:59'],
    [125, 'T+02:05'],
    [3725, 'T+1:02:05'],
    [-3, 'T+00:00'],
  ])('formats %s s as %s', (tSec, expected) => {
    expect(formatClock(tSec)).toBe(expected)
  })
})

describe('formatBattery', () => {
  it('rounds to a whole percent', () => {
    expect(formatBattery(0.876)).toBe('88%')
    expect(formatBattery(0)).toBe('0%')
  })
})
