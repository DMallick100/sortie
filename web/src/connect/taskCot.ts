/**
 * Builds the CoT event a TAK operator would send to task one of our drones: a point of
 * interest (type b-m-p-s-p-i) addressed to the drone's callsign with <marti><dest/></marti>.
 * Mirrors investigate_task_to_cot in sim/src/sortie/adapters/cot/encode.py.
 */

export const INVESTIGATE_TASK_TYPE = 'b-m-p-s-p-i'
/** CoT's "unknown" value for hae, ce, and le. */
const UNKNOWN = '9999999.0'
const TASK_STALE_MS = 10 * 60 * 1000
const COORD_DECIMALS = 7

export interface InvestigateTask {
  readonly taskId: string
  readonly assetId: string
  readonly latDeg: number
  readonly lonDeg: number
  readonly now: Date
}

const XML_ESCAPES: Readonly<Record<string, string>> = {
  '&': '&amp;',
  '<': '&lt;',
  '>': '&gt;',
  '"': '&quot;',
  "'": '&apos;',
}

/** Escapes text for an XML attribute value, so an id can never break out of its quotes. */
export function escapeXml(text: string): string {
  return text.replace(/[&<>"']/g, (c) => XML_ESCAPES[c])
}

function attrs(values: Readonly<Record<string, string>>): string {
  return Object.entries(values)
    .map(([name, value]) => `${name}="${escapeXml(value)}"`)
    .join(' ')
}

function coordinate(value: number, limit: number, name: string): string {
  if (!Number.isFinite(value) || Math.abs(value) > limit) throw new Error(`${name} is out of range`)
  return value.toFixed(COORD_DECIMALS)
}

/** ISO 8601 UTC with milliseconds and a Z, as CoT requires. */
const cotTime = (date: Date): string => date.toISOString()

export function buildInvestigateTaskCot(task: InvestigateTask): string {
  const time = cotTime(task.now)
  const event = attrs({
    version: '2.0',
    uid: task.taskId,
    type: INVESTIGATE_TASK_TYPE,
    how: 'h-e',
    time,
    start: time,
    stale: cotTime(new Date(task.now.getTime() + TASK_STALE_MS)),
  })
  const point = attrs({
    lat: coordinate(task.latDeg, 90, 'Latitude'),
    lon: coordinate(task.lonDeg, 180, 'Longitude'),
    hae: UNKNOWN,
    ce: UNKNOWN,
    le: UNKNOWN,
  })
  return (
    `<?xml version="1.0" encoding="UTF-8"?>\n<event ${event}><point ${point}/>` +
    `<detail><contact callsign="Investigate"/><marti><dest ${attrs({ callsign: task.assetId })}/></marti>` +
    '</detail></event>'
  )
}
