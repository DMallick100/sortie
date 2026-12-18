/** A well-formed report as the server sends it (camelCase JSON), for tests. */
export const REPORT_JSON = {
  preset: 'contested',
  runs: 100,
  seed: 1,
  successes: 72,
  successRate: 0.72,
  ci95: { low: 0.6251, high: 0.7986 },
  perDrone: [
    { assetId: 'uas-1', completedRuns: 88, completionRate: 0.88 },
    { assetId: 'route-2', completedRuns: 81, completionRate: 0.81 },
  ],
  causeCounts: [
    { cause: 'lost', count: 0 },
    { cause: 'returned', count: 26 },
    { cause: 'battery', count: 0 },
    { cause: 'zone_violation', count: 0 },
    { cause: 'incomplete', count: 5 },
  ],
  failurePoints: [{ cause: 'returned', assetId: 'uas-1', latDeg: 40.42, lonDeg: -86.92, tSec: 88.5 }],
  meanFlightTimeSec: 353.2,
  runtimeSec: 0.8,
}
