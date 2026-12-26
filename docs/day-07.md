# Days 7–8: 4D deconfliction against live air traffic

<sub>[README](../README.md) · previous: [day-05](day-05.md) · next: [day-09](day-09.md)</sub>

Goal: answer "will this mission get too close to anything, and if so, what's the smallest change
that fixes it?" Turn on live traffic, click **Check conflicts**, and get every conflict with
manned aircraft, between our own drones, and with keep-out zones. Each one comes with one-click
fixes the server has already re-simulated and verified.

## How to run

```bash
make sim-server   # terminal 1
make web          # terminal 2: http://localhost:5173
```

Import `web/src/import/fixtures/sample-mission.kml`. Under **Airspace**, tick **Show live
traffic**, set **Ground elevation** (KLAF is about 185 m above sea level), and click
**Check conflicts**. The sample mission has one conflict: `uas-1` enters `stadium-tfr`. Click
**Apply: Detour uas-1 around stadium-tfr (+192 m)**, check again (no conflicts), and
**Run 100 rehearsals** on *Nominal*: success goes from 0% to 100%.

## Traffic source: OpenSky Network

`GET https://opensky-network.org/api/states/all?lamin=&lomin=&lamax=&lomax=`, anonymous (no
account, no credentials). We send only `User-Agent: sortie/0.1`; no personal or account
information goes to OpenSky. Limits as of December 2026 (from the OpenSky REST docs, and
confirmed by the `X-Rate-Limit-Remaining` header):

| Limit | Value | What we do |
|---|---|---|
| Daily credits (anonymous, per IP) | 400 | a box costs 1 credit up to 25 sq°, 2 up to 100, 3 up to 400, 4 above; the map never asks for more than 400 sq° (see **Viewport traffic**) |
| Time resolution | 10 s | answers are cached 10 s per box (`opensky.py`) |
| Rate-limited answer | HTTP 429 + `X-Rate-Limit-Retry-After-Seconds` | no calls at all until that time passes |

The web app polls every 15 s per credit a box costs (15 s for a city, 45 s for a few states):
at most about 240 credits an hour, so anonymous access lasts under 2 hours of continuous polling
a day. Boxes are widened to a 0.1° grid on the server (0.5° in the web app).

**Fallback.** If OpenSky times out (8 s), errors, rate-limits us, or sends something unreadable,
the server never crashes and never pretends: it answers with the **recorded** snapshot in
`sim/src/sortie/data/recorded_traffic_klaf.json`. That file is one real OpenSky response
(34 aircraft around KLAF, captured 2026-12-18 02:23 UTC). It is re-timed so its reports read as
if captured at request time (each keeps its real age), cut to the requested box, and labeled
`source: "recorded"` with `recordedAtSec` (the real capture time) and a `notice` saying why. The
panel shows an amber **RECORDED** badge and "(not live)"; live data gets a green **LIVE** badge
and the snapshot time in UTC.

**Search box.** Mission extent (every waypoint and zone corner) plus 1° on each side (about
110 km north-south, 85 km east-west here). Aircraft outside the box when we ask are missed even
if they would fly in during the mission. An airliner covers 1° in about 8 minutes, a slow
light aircraft (the kind that flies low enough to matter) in about 25.

## Separation: the 4D cylinder

"4D" means latitude, longitude, altitude, and **time**. Two things only conflict if they're too
close at the same moment. Picture a cylinder around each drone: radius H, half-height V. A
conflict is:

```
horizontal distance < H   AND   vertical distance < V   (at the same time)
```

Both must be breached. 2 km apart at the same altitude is fine; directly overhead but 300 m
higher is fine.

| Pair | H | V | Constant |
|---|---|---|---|
| drone vs manned aircraft | 1000 m | 150 m (~500 ft) | `AIRCRAFT_HORIZONTAL_M`, `AIRCRAFT_VERTICAL_M` |
| drone vs drone | 100 m | 30 m | `DRONE_HORIZONTAL_M`, `DRONE_VERTICAL_M` |
| drone vs keep-out zone | inside the polygon and between floor and ceiling | | `zones.in_zone` (same check as Monte Carlo) |

Horizontal distance is the great-circle (haversine) distance. **Severity** = `max(h/H, v/V)`:
below 1 means inside the cylinder. The **closest approach** reported for a conflict is its most
severe moment; for a zone it's the entry point.

**Altitudes.** Mission altitudes are heights above the launch area. Aircraft report altitude
above sea level, so the drone's altitude + **ground elevation** (`groundElevationM`, default 0)
is compared with the aircraft's. Leave it at 0 near KLAF and every drone looks 185 m lower than
it is, which hides real conflicts with low traffic. Aircraft altitude is barometric, falling
back to geometric (GPS) if missing. Barometric altitude is pressure altitude (standard
atmosphere, not corrected for the day's pressure), so it can differ from true height above sea
level by tens of meters, sometimes 100+ m. That error is about the size of V. Using geometric
altitude first would match GPS-flying drones better; we kept baro-first as specified.

**Drone paths** come from a nominal `simulate()` (calm air, no failures), so they include turn
radius, climb rate, and launch delays. Mission time `t` maps to wall-clock time
`launchTimeUtc + t`. Drone-vs-drone and zone checks use every 0.5 s sim frame. Aircraft checks
use every 2 s; an airliner moves 500 m in 2 s, so a pass that only barely breaches H can slip
between samples (head-on passes are always caught). Drones still waiting to launch, or already
finished, aren't airborne and can't conflict with traffic. Zone checks look at every frame like
Monte Carlo does, so the two always agree.

## Prediction: constant-velocity dead reckoning

Each aircraft keeps flying its last reported **track** at its last **ground speed** (along a
great circle) and keeps its last **vertical rate**:

```
position(t) = destination(last position, track, ground speed × (t − last report time))
altitude(t) = last altitude + vertical rate × (t − last report time)
```

Missing speed or track count as stationary, missing vertical rate as level. Aircraft on the
ground, or with no position or altitude, are skipped. **This prediction gets worse with time.**
Aircraft turn, level off, follow approach procedures, and land, and nothing here knows. A
conflict 30 s out is believable; one 20 minutes out is a hint. Each aircraft conflict reports
`predictionAgeSec` (how far past the aircraft's last report the prediction reaches), and the
panel shows it ("predicted 4 min past its last report"). There is no clamp at the ground: an
aircraft predicted below ground has clearly landed and just stops being close in altitude.

Launch time must be within 15 minutes before and 6 hours after now: the traffic is a snapshot of
now, and predicting it further out is meaningless.

**Speed.** A pre-check skips most aircraft before any per-sample math: constant velocity means
the aircraft's altitude and position over the drone's flight span lie between its predicted
endpoints (padded 2% for great-circle bulge), so if those can't come within H and V of the
drone's span, it's skipped. Measured: 3 drones × 100 low aircraft right around the mission,
conflicts in 0.01 s, resolution search included 0.38 s.

## Suggested fixes (`resolve.py`)

For each drone with a conflict, find the **smallest** change of each kind that clears **all**
its conflicts at once. "Clears" is never assumed: each candidate route is swapped into a copy
of the mission, re-simulated, and re-checked against every aircraft, every other drone, and
every zone. The first candidate (smallest) that comes back clean wins.

| Kind | Search | Example |
|---|---|---|
| delay | launch later in 30 s steps, up to +10 min (total at most 1 h) | `Delay uas-1 launch 90 s` |
| altitude | shift every waypoint by ±30, ±60, ±90 m (lower first at each size), only if every waypoint stays within **30–120 m** above ground | `Fly uas-1 30 m lower` |
| detour | for keep-out zones: go round the zone's bounding box grown by 150 m (then 300, then 500 m if the drone still clips it) | `Detour uas-1 around stadium-tfr (+192 m)` |

The 120 m ceiling is the US Part 107 limit for small UAS (400 ft); the 30 m floor is our own
assumption for clearing trees, masts, and buildings.

**Detour geometry** (`detour.py`). Work on a flat local map in meters around the zone. Grow the
zone's bounding box by the margin. For each route leg that passes over the zone's polygon, try
going round the box through 1, 2, or 3 neighbouring corners, clockwise or counter-clockwise;
keep paths that never enter the inner half of the margin; pick the shortest. New corner
waypoints get altitudes blended between the leg's ends, and every waypoint's `tSec` is
recomputed at cruise speed (the same rule as the web's `retime`). If a waypoint sits inside the
grown box, there's no detour this way and none is offered.

If a detour clears the zone but an aircraft or drone conflict remains, delay and altitude are
searched on top of the detour ("Detour uas-1 around stadium-tfr (+192 m) and delay launch
60 s"). A drone-vs-drone conflict gets options for both drones; applying either one fixes it.
Drones with conflicts but no verified fix are listed under `unresolved`.

Each option carries the **whole new route** as data. **Apply** swaps it in with
`replaceRoute` (`web/src/domain/editing.ts`), which validates it first and never mutates the old
mission. Applying makes a new mission object, so the old conflict list disappears until you
check again.

## Per-route launch delay

To make delays real, `Route` has an optional `launchDelaySec` (0 to 3600; missing means 0, and
KML import never sets it). In the sim a delayed drone starts with status **`waiting`** at its
launch point (no battery drain) and switches to `flying` once mission time reaches its delay.
The playback shows waiting drones in white. Monte Carlo failure times shift by the delay (same
random draws, so delay 0 gives exactly the old results). Waypoint `tSec` still counts from the
route's own launch.

## API

`GET /api/traffic?lamin=39.4&lomin=-87.94&lamax=41.45&lomax=-85.91`

```json
{
  "source": "live", "snapshotTimeSec": 1797561031, "recordedAtSec": null, "notice": null,
  "bbox": {"lamin": 39.4, "lomin": -87.94, "lamax": 41.45, "lomax": -85.91},
  "aircraft": [{"icao24": "aab09a", "callsign": "SWA1483", "latDeg": 40.49, "lonDeg": -87.21,
    "altM": 11582.4, "groundSpeedMps": 197.8, "trackDeg": 277.8, "verticalRateMps": 0,
    "onGround": false, "positionTimeSec": 1797561030}]
}
```

`callsign`, `altM`, `groundSpeedMps`, `trackDeg`, `verticalRateMps` may be `null`. The response
also has `"credits": {"usedTodayEstimate": 5, "remaining": 375, "dailyLimit": 400}`. `422` for a
missing, non-numeric, inverted, or antimeridian-crossing box, or one larger than 400 sq° once
widened to the 0.1° grid. **Check conflicts** still limits the mission's own box to 25 sq°.

`POST /api/deconflict`

```json
{"mission": {...Mission JSON...}, "launchTimeUtc": "2026-12-18T15:00:00Z",
 "includeTraffic": true, "groundElevationM": 185}
```

Only `mission` is required. Defaults: launch now, traffic on, ground elevation 0. Response:

```json
{
  "launchTimeUtc": "2026-12-18T02:30:32+00:00",
  "traffic": {"source": "live", "snapshotTimeSec": 1797561031, "recordedAtSec": null,
              "notice": null, "aircraftCount": 35},
  "separation": {"aircraft": {"horizontalM": 1000, "verticalM": 150},
                 "drone": {"horizontalM": 100, "verticalM": 30}},
  "groundElevationM": 185,
  "conflicts": [{"id": "zone|uas-1|stadium-tfr|241", "kind": "zone", "assetId": "uas-1",
    "other": "stadium-tfr", "startTSec": 241, "endTSec": 273.5,
    "closest": {"tSec": 241, "horizontalM": 0, "verticalM": 0, "latDeg": 40.4339,
                "lonDeg": -86.9151, "altM": 150},
    "predictionAgeSec": null}],
  "resolutions": [{"assetId": "uas-1", "kinds": ["detour"],
    "description": "Detour uas-1 around stadium-tfr (+192 m)",
    "route": {"assetId": "uas-1", "waypoints": [...], "launchDelaySec": 0},
    "addedDelaySec": 0, "altitudeOffsetM": 0, "addedDistanceM": 192.3}],
  "unresolved": []
}
```

`kind` is `aircraft`, `drone`, or `zone`; `other` is a callsign (or ICAO24 address), an asset
id, or a zone id. `traffic` is `null` when `includeTraffic` is false. Errors are
`{"detail": "..."}`: `400` not JSON, `422` invalid (bad launch time, no timezone, out of range,
mission too spread out for one traffic request, ...), `500` server fault. Both endpoints run in a
worker thread (`asyncio.to_thread`).

## Code map

| File | Role |
|---|---|
| `sim/src/sortie/traffic.py` | `Aircraft`, `BoundingBox`, `TrafficSnapshot`, OpenSky row parsing, `predict`, recorded snapshot |
| `sim/src/sortie/opensky.py` | HTTP client: bbox-keyed cache, 429 back-off, recorded fallback |
| `sim/src/sortie/credits.py` | OpenSky credit tiers by area, per-UTC-day credit meter |
| `sim/src/sortie/deconflict.py` | separation rules, `find_conflicts`, `Conflict` |
| `sim/src/sortie/detour.py` | route-around-a-zone geometry, `retime` |
| `sim/src/sortie/resolve.py` | verified fix search, `Resolution` |
| `sim/src/sortie/airspace_request.py`, `airspace.py`, `airspace_wire.py` | validation, orchestration, camelCase JSON |
| `web/src/airspace/` | parsers, API client, formatting, polling and check hooks, panel, conflict list |
| `web/src/airspace/viewport.ts`, `drawn.ts` | view rectangle → fetch box, credit tiers, zoom-in limit; which aircraft to draw |
| `web/src/map/aircraft.ts`, `conflicts.ts` | aircraft arrows and conflict rings, each in its own Cesium data source |
| `web/src/map/viewWatch.ts`, `devView.ts` | reports the camera's view once it settles; dev-only `?view=` start position |
| `web/src/sim/http.ts` | shared fetch + error messages (also used by Analyze) |

Aircraft are drawn at ground level, like a radar scope, with altitude in the label: airliners at
11 km would otherwise sit above the camera and vanish.

## Viewport traffic

**Show live traffic** follows the camera, not the mission: zoom in on San Jose and you get Bay
Area aircraft, and nothing is fetched for Florida. **Check conflicts** is unchanged: it still
uses the mission's own box (extent + 1°).

**From camera to request** (`web/src/map/viewWatch.ts`, `web/src/airspace/viewport.ts`):

1. When the camera stops (`camera.moveEnd`) and stays still for 750 ms (`VIEW_SETTLE_MS`), the
   map reports `camera.computeViewRectangle()` in degrees. Cesium returns nothing when the camera
   sees no ground (looking at sky, or zoomed so far out the globe is a dot): the panel says to
   tilt toward the ground and nothing is fetched.
2. A view across the 180th meridian (`west > east`, e.g. Fiji) is clamped to its larger side.
   OpenSky takes one box that can't cross the line, and two requests would cost double. The
   server rejects crossing boxes with a 422.
3. The box is widened outward to a 0.5° grid (`VIEW_GRID_DEG`), so small pans ask for the same
   box and hit the server's 10 s cache.
4. If the widened box is over 400 sq° (`MAX_FETCH_AREA_SQ_DEG`, roughly a few US states), the
   panel says **Zoom in to see live traffic** and the aircraft are cleared. Otherwise the box is
   fetched immediately and re-polled.

**Stale answers.** A new box aborts the old request (`AbortController`), and an answer is only
used if its echoed `bbox` is exactly the box we asked about (`isCurrentAnswer`). While a new box
loads, the previous aircraft stay, but only those inside the current view are drawn.

**Credits.** Square degrees are latitude range × longitude range, so a box near the poles costs
more than the same-looking view at the equator.

| Widened box | Credits per request | Poll interval | Credits per hour |
|---|---|---|---|
| ≤ 25 sq° (a metro area) | 1 | 15 s | 240 |
| ≤ 100 sq° | 2 | 30 s | 240 |
| ≤ 400 sq° (a few states) | 3 | 45 s | 240 |
| bigger | 4 | not fetched: "Zoom in" | 0 |

Polling slows as boxes get pricier (`pollIntervalMs`), so credits per hour stay flat. The panel
shows "~N of 400 OpenSky credits used today (estimate)": the server counts what it spent per UTC
day (`credits.py`). It's an estimate because other programs on the same IP spend credits too and
a restart forgets. When OpenSky sends `X-Rate-Limit-Remaining`, the panel adds "OpenSky says N
left". 429 answers aren't counted.

**Shared cache.** The server caches each box for 10 s, and a fresh *live* answer for a box also
serves any box inside it, cut down to that box. If the mission is on screen, **Check conflicts**
reuses the viewport's answer and costs nothing. Recorded answers are only reused for their own box.

**Recorded fallback outside Indiana.** The recorded snapshot only covers Lafayette, IN
(39.4–41.5° N, 85.9–88° W). If OpenSky fails and the view misses that area, the answer is an
empty list with "Live traffic unavailable right now; recorded data only covers Lafayette, IN."
A view that partly overlaps gets the recorded aircraft inside it, plus a notice that recorded
data only covers Lafayette. It is always labeled **RECORDED**, never live.

**Drawing.** Only aircraft inside the visible rectangle are drawn, at most 300
(`MAX_DRAWN_AIRCRAFT`), nearest the middle of the view first. Aircraft reporting `onGround`
(parked or taxiing) are hidden unless **Show aircraft on the ground** is ticked, and they never
count against the cap: the panel says "42 airborne (+18 on ground hidden)", or "showing 300 of
340 airborne" when the cap applies. Deconfliction skips on-ground aircraft regardless.
Callsign/altitude labels only appear when the camera is within 100 km of the aircraft
(`LABEL_MAX_DISTANCE_M` in `web/src/map/aircraft.ts`); the arrows are always drawn. On each refresh, aircraft already on the map are moved in
place rather than re-created.

**Dev shortcut.** In `npm run dev` only, `http://localhost:5173/?view=37.33,-121.89,60` starts
the camera over San Jose from 60 km up (`lat,lon,heightKm`). Production builds ignore it.

