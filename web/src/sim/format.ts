import type { VehicleStatus } from './messages'

const SECONDS_PER_MINUTE = 60
const SECONDS_PER_HOUR = 3600
const PERCENT = 100

const pad2 = (n: number) => String(n).padStart(2, '0')

/** Sim clock as T+mm:ss, or T+h:mm:ss once past an hour. */
export function formatClock(tSec: number): string {
  const total = Math.max(0, Math.floor(tSec))
  const hours = Math.floor(total / SECONDS_PER_HOUR)
  const minutes = Math.floor((total % SECONDS_PER_HOUR) / SECONDS_PER_MINUTE)
  const seconds = total % SECONDS_PER_MINUTE
  const mmss = `${pad2(minutes)}:${pad2(seconds)}`
  return hours > 0 ? `T+${hours}:${mmss}` : `T+${mmss}`
}

export function formatBattery(batteryFrac: number): string {
  return `${Math.round(batteryFrac * PERCENT)}%`
}

export const STATUS_LABELS: Readonly<Record<VehicleStatus, string>> = {
  waiting: 'waiting to launch',
  flying: 'flying',
  returning: 'returning home',
  complete: 'complete',
  battery_depleted: 'battery depleted',
  returned: 'returned (lost link)',
  lost: 'lost',
}
