# Days 5–6: failure injection and Monte Carlo

<sub>[README](../README.md) · previous: [day-04](day-04.md) · next: [day-07](day-07.md)</sub>

Goal: answer "how likely is this mission to work under contested conditions?" with a number and
an honest error bar. Pick conditions, click **Run 100 rehearsals**, and get a success rate with
its 95% confidence interval, failures broken down by cause, per-drone completion, and every
failure location drawn on the map.

## How to run

```bash
make sim-server   # terminal 1
make web          # terminal 2: http://localhost:5173
```

Import `web/src/import/fixtures/sample-mission.kml`, pick **Conditions**, click
**Run 100 rehearsals**. Note: in the sample mission, `uas-1` flies straight through the stadium
keep-out zone, so nominal runs fail 100% of the time on a zone violation. That's the point
of the check.

## Failure models (`sim/src/sortie/failures.py`)

Each run draws its own failures from a `random.Random` seeded from the batch seed; the global
RNG is never used. Same mission + preset + seed gives the same report.

| Model | What it does | Assumptions |
|---|---|---|
| Wind | One constant wind per run: speed uniform in `[0, max]`, direction uniform in `[0°, 360°)`. Ground velocity = air velocity + wind. | No gusts, no altitude change. Drones point at the target (no crab correction), so crosswinds curve the track. Battery drain is per second, so a headwind leg costs more battery per km. |
| GPS loss | Per drone, with probability `p`, one outage starting at a uniform time in the event window, lasting a uniform `[min, max]` seconds. Meanwhile the drone **dead-reckons**: its position estimate moves at airspeed along the heading it believes it has. | Two error sources: the wind (it can't measure it without GPS) and a heading error that follows a random walk, `N(0, σ²·dt)` per step, so after T s its spread is `σ·√T`. When GPS returns, the estimate snaps back to the truth. A waypoint "reached" by the estimate but really more than 100 m away counts as **missed**. |
| Comms loss | Per drone, with probability `p`, the link drops at a uniform time. The drone flies back to its launch point and ends `returned`. | Lost-link behavior is return-to-launch, which counts as not completing the mission. The link never comes back. |
| Attrition | Per drone, with probability `p`, it's lost at a uniform time (status `lost`). | The cause isn't modeled (shot down, crash, bird strike). |

**Event window** = 90% of the drone's planned flight time (route length ÷ cruise speed), so a
failure drawn for a flight happens while that drone is still in the air.

Presets:

| Preset | Wind max | GPS loss | Outage | Heading walk | Comms loss | Attrition |
|---|---|---|---|---|---|---|
| `nominal` | 0 | 0 | none | none | 0 | 0 |
| `contested` | 0 | 30% | 30–120 s | 1°/√s | 10% | 0 |
| `harsh` | 8 m/s | 30% | 30–120 s | 1°/√s | 10% | 5% |

`nominal` gives exactly the same flight as the day-3 engine: calm air takes the old code path,
and a test checks the frames are equal.

## Success definition

A run **succeeds** only if every drone finishes its route (`complete`), misses no waypoint, AND
no drone ever enters a keep-out zone polygon while inside that zone's altitude band. A zone check
is ray casting (count how many polygon edges a ray from the point crosses; odd means inside)
plus `floor ≤ alt ≤ ceiling`.

Failure causes are counted per **drone-run** (each drone in each run). A drone counts once per
cause:

| Cause | Meaning | Map dot placed at |
|---|---|---|
| `lost` | attrition | where it was lost |
| `returned` | lost link, flew home | where the link dropped |
| `battery` | battery ran out in the air | where it ran out |
| `zone_violation` | entered a keep-out zone | where it first entered |
| `incomplete` | missed a waypoint, or still flying at the 2-hour limit | first miss / last position |

## The 95% Wilson interval, simply

72 successes out of 100 runs means about 72%, but another 100 runs might give 65% or 79%.
The confidence interval is the range of true success rates that would plausibly have produced
what we saw.

The textbook interval `p ± 1.96·√(p(1−p)/n)` breaks at the edges: 100/100 gives "100% ± 0%",
claiming certainty after only 100 tries. The **Wilson** interval fixes that. It nudges the
center toward 50% by `z²/2n` and widens a little, so it always stays inside 0–100%:

```
center     = (p + z²/2n) / (1 + z²/n)
half-width = z · √(p(1−p)/n + z²/4n²) / (1 + z²/n)        z = 1.96 for 95%
```

Examples: 50/100 gives 40.4–59.6%, 100/100 gives 96.3–100%, and 0/100 gives 0–3.7%. The panel
shows `72% ± 9%` when the interval is roughly symmetric. Near 0% or 100% it is lopsided, so the
panel shows the range instead, e.g. `0% (0–4%)`. To halve the width, run about 4× as many
rehearsals.

## API

`POST /api/analyze` (proxied by Vite in dev, like `/ws/rehearse`):

```json
{"mission": {...Mission JSON...}, "preset": "contested", "runs": 100, "seed": 1}
```

`mission` is required. Defaults: `preset` `nominal`, `runs` 100 (1–1000), `seed` 1 (0 to 2⁵³−1).
The batch runs in a worker thread (`asyncio.to_thread`).

Response `200`:

```json
{
  "preset": "contested", "runs": 100, "seed": 1,
  "successes": 72, "successRate": 0.72, "ci95": {"low": 0.625, "high": 0.799},
  "perDrone": [{"assetId": "uas-1", "completedRuns": 88, "completionRate": 0.88}],
  "causeCounts": [{"cause": "lost", "count": 0}, {"cause": "returned", "count": 26}, ...],
  "failurePoints": [{"cause": "returned", "assetId": "uas-1", "latDeg": 40.42, "lonDeg": -86.92, "tSec": 88.5}],
  "meanFlightTimeSec": 353.2, "runtimeSec": 0.8
}
```

Errors are `{"detail": "..."}`: `400` for a body that isn't JSON (NaN/Infinity included), `422`
for an invalid request (unknown preset, runs out of range, bad mission), `500` for a server fault
(details stay in the server log). If the sim isn't running, Vite answers `502` and the panel says
`Start the simulator: make sim-server`.

## Code map

| File | Role |
|---|---|
| `sim/src/sortie/disturbance.py` | `Wind`, `StepEnv` (one drone, one step), `DroneFailures`, `Disturbance` (one run) |
| `sim/src/sortie/navigation.py` | wind-blown ground track, dead-reckoning estimate |
| `sim/src/sortie/vehicle.py` | `step(..., env=CALM)`: new statuses `returning`, `returned`, `lost` |
| `sim/src/sortie/engine.py` | `simulate(..., disturbance=None)` |
| `sim/src/sortie/failures.py` | `FailureConfig`, presets, `sample_disturbance` |
| `sim/src/sortie/zones.py` | ray casting, altitude band, first entry per drone and zone |
| `sim/src/sortie/stats.py` | `wilson_interval` |
| `sim/src/sortie/montecarlo.py` | `run_batch` → `BatchReport` |
| `sim/src/sortie/analysis_request.py`, `report_wire.py` | request validation, camelCase JSON |
| `web/src/analysis/` | report parser, formatting, fetch client, hook, panel, cause chart |
| `web/src/map/failures.ts` | failure dots in their own Cesium data source |

The cause colors are dark-mode categorical slots 1–5 from the dataviz reference palette, checked
with its validator against the panel background (worst adjacent CVD ΔE 11.1). Each bar has a
text label and a value, so color is never the only cue. Map dots can only be told apart by
color (five hues on a map is more than the validator clears for every pair), so the chart
doubles as the legend.
