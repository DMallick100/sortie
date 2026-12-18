import { useCallback, useEffect, useReducer, useRef } from 'react'
import type { Mission } from '../domain/mission'
import { parseServerMessage } from './messages'
import { IDLE, rehearsalReducer, type RehearsalEvent, type RehearsalState } from './rehearsalState'

/** Same origin as the page; Vite's dev server proxies it to the Python sim (vite.config.ts). */
const REHEARSE_PATH = '/ws/rehearse'
export const SERVER_DOWN_MESSAGE = 'Start the simulator: make sim-server'
const CONNECTION_LOST_MESSAGE = 'Lost the connection to the simulator.'
/** Give up on a socket that hasn't opened by then (e.g. a proxy that never answers). */
const CONNECT_TIMEOUT_MS = 5000

export interface Rehearsal extends RehearsalState {
  readonly start: (mission: Mission, speed: number) => void
  readonly pause: () => void
  readonly resume: () => void
  readonly setSpeed: (speed: number) => void
  readonly stop: () => void
}

function rehearseUrl(): string {
  const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:'
  return `${protocol}//${window.location.host}${REHEARSE_PATH}`
}

/** Runs one rehearsal at a time over a WebSocket and exposes its latest frame and status. */
export function useRehearsal(): Rehearsal {
  const [state, dispatch] = useReducer(rehearsalReducer, IDLE)
  const socketRef = useRef<WebSocket | null>(null)

  const send = useCallback((message: object) => {
    const socket = socketRef.current
    if (socket?.readyState === WebSocket.OPEN) socket.send(JSON.stringify(message))
  }, [])

  const closeSocket = useCallback(() => {
    socketRef.current?.close()
    socketRef.current = null
  }, [])

  const start = useCallback(
    (mission: Mission, speed: number) => {
      closeSocket()
      const socket = new WebSocket(rehearseUrl())
      socketRef.current = socket
      dispatch({ kind: 'started' })
      // Events from an older socket (replaced by a newer start) are ignored.
      const report = (event: RehearsalEvent) => {
        if (socketRef.current === socket) dispatch(event)
      }
      wireSocket(socket, { mission, speed }, report, () => {
        if (socketRef.current === socket) socketRef.current = null
      })
    },
    [closeSocket],
  )

  const pause = useCallback(() => {
    send({ type: 'pause' })
    dispatch({ kind: 'paused' })
  }, [send])

  const resume = useCallback(() => {
    send({ type: 'resume' })
    dispatch({ kind: 'resumed' })
  }, [send])

  const setSpeed = useCallback((speed: number) => send({ type: 'speed', speed }), [send])

  const stop = useCallback(() => {
    send({ type: 'stop' })
    closeSocket()
    dispatch({ kind: 'stopped' })
  }, [send, closeSocket])

  // Close the socket when the component using this hook goes away.
  useEffect(() => closeSocket, [closeSocket])

  return { ...state, start, pause, resume, setSpeed, stop }
}

interface StartPayload {
  readonly mission: Mission
  readonly speed: number
}

/** Attaches the socket's event handlers; every outcome is reported as a RehearsalEvent. */
function wireSocket(
  socket: WebSocket,
  payload: StartPayload,
  report: (event: RehearsalEvent) => void,
  onFinished: () => void,
): void {
  let opened = false
  let finished = false
  // Closing a socket that is still connecting fires onclose, which reports "server down".
  const connectTimer = window.setTimeout(() => socket.close(), CONNECT_TIMEOUT_MS)

  socket.onopen = () => {
    window.clearTimeout(connectTimer)
    opened = true
    socket.send(JSON.stringify({ type: 'start', ...payload }))
  }

  socket.onmessage = (event: MessageEvent) => {
    try {
      const message = parseServerMessage(String(event.data))
      report({ kind: 'message', message })
      if (message.type !== 'frame') finished = true
    } catch (error) {
      finished = true
      report({ kind: 'failed', error: error instanceof Error ? error.message : String(error) })
      socket.close()
    }
  }

  // The browser hides why a socket failed; onclose always follows, so handle it all there.
  socket.onclose = () => {
    window.clearTimeout(connectTimer)
    // Report before onFinished: report() ignores sockets that are no longer the current one.
    if (!finished) {
      report({ kind: 'failed', error: opened ? CONNECTION_LOST_MESSAGE : SERVER_DOWN_MESSAGE })
    }
    onFinished()
  }
}
