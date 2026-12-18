/** Server answers for the Connect tests, shaped like sim/src/sortie/cot_wire.py output. */

export const STATUS_OFF = {
  enabled: false,
  transport: null,
  host: null,
  port: null,
  multicast: false,
  maxRateHz: null,
  sentCount: 0,
  lastError: null,
  configError: null,
}

export const STATUS_MULTICAST = {
  ...STATUS_OFF,
  enabled: true,
  transport: 'udp',
  host: '239.2.3.1',
  port: 6969,
  multicast: true,
  maxRateHz: 1,
  sentCount: 12,
}

export const EVENT = {
  uid: 'web-task-1',
  type: 'b-m-p-s-p-i',
  how: 'h-e',
  time: '2026-12-17T15:00:00.000Z',
  stale: '2026-12-17T15:10:00.000Z',
  callsign: 'Investigate',
}

export const REPLAN = {
  assetId: 'uas-1',
  insertedIndex: 1,
  addedDistanceM: 1955.08,
  addedTimeSec: 130.29,
  route: {
    assetId: 'uas-1',
    waypoints: [
      { latDeg: 40.4123, lonDeg: -86.9369, altM: 120, tSec: 0 },
      { latDeg: 40.42, lonDeg: -86.95, altM: 120, tSec: 93.4 },
      { latDeg: 40.43, lonDeg: -86.91, altM: 150, tSec: 331 },
      { latDeg: 40.445, lonDeg: -86.93, altM: 150, tSec: 489.4 },
    ],
    launchDelaySec: 0,
  },
  feasible: true,
  outcome: 'complete',
  finishTSec: 489,
  batteryFrac: 0.8,
  reason: null,
}

export const TASK_RESULT = {
  kind: 'task',
  event: EVENT,
  task: { taskId: 'web-task-1', assetId: 'uas-1', kind: 'investigate', target: { latDeg: 40.42, lonDeg: -86.95 }, remarks: null },
  replan: REPLAN,
}

export const TRACK_RESULT = {
  kind: 'track',
  event: { ...EVENT, uid: 'ANDROID-1', type: 'a-n-A-C-F', how: 'm-g', callsign: 'N123' },
  track: { trackId: 'ANDROID-1', kind: 'aircraft', latDeg: 40.42, lonDeg: -86.93, altM: 533, timeSec: 1, headingDeg: 90, speedMps: 50, batteryFrac: null },
}
