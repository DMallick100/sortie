/**
 * GET /api/cot/status (sim/src/sortie/cot_wire.py): where rehearsal positions go as CoT.
 */
import { asObject, bool, num, oneOf, optNum, optStr, ServerMessageError } from '../sim/validate'

export const COT_TRANSPORTS = ['udp', 'tcp'] as const
export type CotTransport = (typeof COT_TRANSPORTS)[number]

export interface CotStatus {
  readonly enabled: boolean
  readonly transport: CotTransport | null
  readonly host: string | null
  readonly port: number | null
  readonly multicast: boolean
  readonly maxRateHz: number | null
  readonly sentCount: number
  /** The last send failure, e.g. an unreachable TAK server; null once sending works again. */
  readonly lastError: string | null
  /** Why SORTIE_COT_URL (or an altitude setting) was refused at startup. */
  readonly configError: string | null
}

export function parseCotStatus(data: unknown): CotStatus {
  const obj = asObject(data, 'CoT status')
  const enabled = bool(obj, 'enabled')
  const status: CotStatus = {
    enabled,
    transport: obj.transport === null ? null : oneOf(obj, 'transport', COT_TRANSPORTS, 'CoT transport'),
    host: optStr(obj, 'host'),
    port: optNum(obj, 'port'),
    multicast: bool(obj, 'multicast'),
    maxRateHz: optNum(obj, 'maxRateHz'),
    sentCount: num(obj, 'sentCount'),
    lastError: optStr(obj, 'lastError'),
    configError: optStr(obj, 'configError'),
  }
  if (enabled && (status.transport === null || status.host === null || status.port === null)) {
    throw new ServerMessageError('Expected an enabled CoT output to have a transport, host, and port')
  }
  return status
}

/** "Off", "UDP multicast 239.2.3.1:6969", "UDP 127.0.0.1:6969", or "TCP takserver:8087". */
export function describeCotOutput(status: CotStatus): string {
  if (!status.enabled || status.transport === null) return 'Off'
  const kind = status.transport === 'udp' ? (status.multicast ? 'UDP multicast' : 'UDP') : 'TCP'
  return `${kind} ${status.host}:${status.port}`
}
