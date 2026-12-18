import { describe, expect, it } from 'vitest'
import { EVENT, REPLAN, TASK_RESULT, TRACK_RESULT } from './fixtures'
import { parseIngestResult, parsePreview } from './ingest'

describe('parseIngestResult', () => {
  it('reads a task with its re-plan', () => {
    const result = parseIngestResult(TASK_RESULT)
    expect(result.kind).toBe('task')
    if (result.kind !== 'task') return
    expect(result.assetId).toBe('uas-1')
    expect(result.replan?.route.waypoints).toHaveLength(4)
    expect(result.replan?.feasible).toBe(true)
  })

  it('reads a task without a re-plan', () => {
    const result = parseIngestResult({ ...TASK_RESULT, replan: null })
    expect(result.kind === 'task' && result.replan).toBeNull()
  })

  it('reads a track', () => {
    const result = parseIngestResult(TRACK_RESULT)
    expect(result).toMatchObject({ kind: 'track', trackId: 'ANDROID-1', trackKind: 'aircraft' })
    expect(result.event.callsign).toBe('N123')
  })

  it('rejects unknown kinds and malformed re-plans', () => {
    expect(() => parseIngestResult({ ...TASK_RESULT, kind: 'chat' })).toThrow('Unknown ingest result kind: chat')
    expect(() => parseIngestResult({ ...TASK_RESULT, replan: { ...REPLAN, feasible: 'yes' } })).toThrow(
      'Expected feasible to be true or false',
    )
    expect(() => parseIngestResult({ ...TASK_RESULT, event: { ...EVENT, uid: 1 } })).toThrow('Expected uid to be a string')
  })
})

describe('parsePreview', () => {
  it('reads the xml', () => {
    expect(parsePreview({ xml: '<event/>', uid: 'sortie-uas-1', type: 'a-f-A-M-F-Q' }).uid).toBe('sortie-uas-1')
    expect(() => parsePreview({ uid: 'x' })).toThrow('Expected xml to be a string')
  })
})
