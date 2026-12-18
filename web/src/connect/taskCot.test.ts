import { describe, expect, it } from 'vitest'
import { buildInvestigateTaskCot, escapeXml, INVESTIGATE_TASK_TYPE } from './taskCot'
// The same bytes sim/tests/test_cot_web_contract.py feeds to the Python CoT parser.
import SHARED_FIXTURE from '../../../sim/tests/fixtures/web-task.xml?raw'

const TASK = {
  taskId: 'web-task-1',
  assetId: 'uas-1',
  latDeg: 40.42,
  lonDeg: -86.95,
  now: new Date('2026-12-17T15:00:00.000Z'),
}

describe('buildInvestigateTaskCot', () => {
  it('matches the fixture the Python parser is tested against', () => {
    expect(buildInvestigateTaskCot(TASK)).toBe(SHARED_FIXTURE.trimEnd())
  })

  it('is a point of interest addressed to one drone, stale 10 minutes later', () => {
    const xml = buildInvestigateTaskCot(TASK)
    expect(xml).toContain(`type="${INVESTIGATE_TASK_TYPE}"`)
    expect(xml).toContain('time="2026-12-17T15:00:00.000Z"')
    expect(xml).toContain('stale="2026-12-17T15:10:00.000Z"')
    expect(xml).toContain('<point lat="40.4200000" lon="-86.9500000" hae="9999999.0"')
    expect(xml).toContain('<marti><dest callsign="uas-1"/></marti>')
  })

  it('escapes a hostile asset id instead of letting it add markup', () => {
    const xml = buildInvestigateTaskCot({ ...TASK, assetId: 'x"/><dest callsign="evil' })
    expect(xml).toContain('callsign="x&quot;/&gt;&lt;dest callsign=&quot;evil"')
    expect(xml.match(/<dest /g)).toHaveLength(1)
  })

  it('refuses coordinates off the globe', () => {
    expect(() => buildInvestigateTaskCot({ ...TASK, latDeg: 91 })).toThrow('Latitude is out of range')
    expect(() => buildInvestigateTaskCot({ ...TASK, lonDeg: Number.NaN })).toThrow('Longitude is out of range')
  })
})

describe('escapeXml', () => {
  it('escapes all five XML special characters', () => {
    expect(escapeXml(`<a href="x">'&'</a>`)).toBe('&lt;a href=&quot;x&quot;&gt;&apos;&amp;&apos;&lt;/a&gt;')
  })
})
