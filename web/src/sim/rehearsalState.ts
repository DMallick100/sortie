/**
 * Rehearsal state as a pure reducer: (old state, event) -> new state. The hook in
 * useRehearsal.ts feeds it socket events; keeping the rules here makes them testable.
 */
import type { FrameMessage, ServerMessage, VehicleSummary } from './messages'

export type RehearsalStatus = 'idle' | 'running' | 'paused' | 'done' | 'error'

export interface RehearsalState {
  readonly status: RehearsalStatus
  readonly frame: FrameMessage | null
  readonly summary: readonly VehicleSummary[] | null
  readonly error: string | null
}

export type RehearsalEvent =
  | { readonly kind: 'started' }
  | { readonly kind: 'message'; readonly message: ServerMessage }
  | { readonly kind: 'paused' }
  | { readonly kind: 'resumed' }
  | { readonly kind: 'stopped' }
  | { readonly kind: 'failed'; readonly error: string }

export const IDLE: RehearsalState = { status: 'idle', frame: null, summary: null, error: null }

export function rehearsalReducer(state: RehearsalState, event: RehearsalEvent): RehearsalState {
  switch (event.kind) {
    case 'started':
      return { ...IDLE, status: 'running' }
    case 'message':
      return applyMessage(state, event.message)
    case 'paused':
      return state.status === 'running' ? { ...state, status: 'paused' } : state
    case 'resumed':
      return state.status === 'paused' ? { ...state, status: 'running' } : state
    case 'stopped':
      return IDLE
    case 'failed':
      return { ...state, status: 'error', error: event.error }
  }
}

function applyMessage(state: RehearsalState, message: ServerMessage): RehearsalState {
  switch (message.type) {
    case 'frame':
      return { ...state, frame: message }
    case 'done':
      return { ...state, status: 'done', summary: message.summary }
    case 'error':
      return { ...state, status: 'error', error: message.message }
  }
}
