import { describe, expect, it } from 'vitest'
import type { FrameMessage } from './messages'
import { IDLE, rehearsalReducer, type RehearsalState } from './rehearsalState'

const frame: FrameMessage = { type: 'frame', tSec: 5, vehicles: [] }
const running: RehearsalState = { ...IDLE, status: 'running' }

describe('rehearsalReducer', () => {
  it('starts fresh, clearing a previous error', () => {
    const failed: RehearsalState = { ...IDLE, status: 'error', error: 'boom' }
    expect(rehearsalReducer(failed, { kind: 'started' })).toEqual(running)
  })

  it('keeps the latest frame without mutating the old state', () => {
    const next = rehearsalReducer(running, { kind: 'message', message: frame })
    expect(next.frame).toBe(frame)
    expect(running.frame).toBeNull()
  })

  it('pauses and resumes only from the matching status', () => {
    const paused = rehearsalReducer(running, { kind: 'paused' })
    expect(paused.status).toBe('paused')
    expect(rehearsalReducer(paused, { kind: 'resumed' }).status).toBe('running')
    expect(rehearsalReducer(IDLE, { kind: 'paused' })).toBe(IDLE)
    expect(rehearsalReducer(running, { kind: 'resumed' })).toBe(running)
  })

  it('finishes with the summary and keeps the last frame on screen', () => {
    const withFrame = rehearsalReducer(running, { kind: 'message', message: frame })
    const summary = [{ assetId: 'a', status: 'complete' as const, distanceFlownM: 1, batteryFrac: 0.5 }]
    const done = rehearsalReducer(withFrame, { kind: 'message', message: { type: 'done', tSec: 5, summary } })
    expect(done).toEqual({ ...withFrame, status: 'done', summary })
  })

  it('records server and connection errors', () => {
    const serverError = rehearsalReducer(running, {
      kind: 'message',
      message: { type: 'error', message: 'bad mission' },
    })
    expect(serverError).toMatchObject({ status: 'error', error: 'bad mission' })
    expect(rehearsalReducer(running, { kind: 'failed', error: 'lost' })).toMatchObject({
      status: 'error',
      error: 'lost',
    })
  })

  it('stop returns to idle and clears the drones', () => {
    const withFrame = rehearsalReducer(running, { kind: 'message', message: frame })
    expect(rehearsalReducer(withFrame, { kind: 'stopped' })).toEqual(IDLE)
  })
})
