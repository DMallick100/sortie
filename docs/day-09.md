# Day 9: Connect, Sortie speaks Cursor-on-Target

<sub>[README](../README.md) · previous: [day-07](day-07.md) · next: [nav detector](nav-detector.md)</sub>

Goal: hand Sortie's drones to the systems soldiers already look at, and take tasks back from
them. While a rehearsal runs, every drone goes out as a Cursor-on-Target (CoT) event about once
a second. An operator's "go look at this point" comes back in as CoT, and Sortie re-plans the
drone's route and checks the new route by simulating it.

Anduril Lattice sandbox access was denied (individuals aren't supported), so this is CoT only.
The `Adapter` interface (`sim/src/sortie/adapters/base.py`) is unchanged and vendor-neutral, so
a Lattice adapter can plug in later (see the end of this page).

## How to run

```bash
# terminal 1: rehearsal server, sending CoT to the standard TAK multicast group
cd sim && SORTIE_COT_URL=udp://239.2.3.1:6969 SORTIE_GROUND_ELEVATION_M=185 \
  uv run uvicorn sortie.server:app --port 8000
make web          # terminal 2: http://localhost:5173
```

CoT output is **off unless `SORTIE_COT_URL` is set**. Import
`web/src/import/fixtures/sample-mission.kml`. Under **Connect** you'll see:

- **CoT output:** `Off`, `UDP multicast 239.2.3.1:6969`, `UDP 127.0.0.1:47969`, or
  `TCP takserver:8087`, plus how many events have been sent. A bad URL shows its error in red.
- **Preview CoT for uas-1** shows the exact XML Sortie would send for the selected drone. During
  a rehearsal that's its current position; otherwise it's the drone sitting at its launch point.
- **Simulate incoming task** puts the map in task mode. Click a point and the browser builds the
  CoT event a TAK operator would send (a point of interest addressed to the drone) and posts it
  to `/api/cot/ingest`. The server parses it, inserts the point as the drone's next waypoint,
  re-simulates, and the new route replaces the old one on the map. The XML that was sent is
  shown under **CoT task sent**.

## What CoT is, and why the military uses it

Cursor-on-Target started at MITRE around 2002 for the US Air Force. The idea was that a
target picked on one system (a "cursor on a target") should show up on every other system
without a custom link for each pair. It is a tiny XML schema: **what** something is, **where**,
**when**, and **how sure** we are. Each system writes it and reads it once, instead of building
N×N translators.

Today it's the common language of the TAK family: ATAK (Android), iTAK (iOS), WinTAK, TAK
Server, and many drone, sensor, and radio gateways. It's popular because it is:

- **simple**: one `<event>` of a few hundred bytes. It fits in a UDP datagram and works over
  poor radio links;
- **self-describing**: the `type` string is a MIL-STD-2525 path, so a receiver that only knows
  `a-h-G` (hostile ground) can still draw a generic symbol for `a-h-G-E-V-A-T` (tank);
- **self-expiring**: every event has a `stale` time. Nobody has to send "delete"; markers grey
  out and disappear when updates stop;
- **extensible**: anything a receiver doesn't understand inside `<detail>` is ignored, not
  rejected.

## Event anatomy: a real event Sortie sent

Captured on 127.0.0.1 during a 10× rehearsal of the sample mission, with
`SORTIE_GROUND_ELEVATION_M=185` (indented here; on the wire it's one line):

```xml
<?xml version='1.0' encoding='utf-8'?>
<event version="2.0"                       CoT schema version; the only one in use
       uid="sortie-uas-1"                  WHO: stable identity. Same uid = move the marker
       type="a-f-A-M-F-Q"                  WHAT: atom, friend, Air, Military, Fixed wing, UAV
       how="m-s"                           HOW: machine, simulated (a real drone sends m-g, GPS)
       time="2026-12-18T03:06:27.514Z"     WHEN it was produced (UTC, ms, Z)
       start="2026-12-18T03:06:27.514Z"    valid from
       stale="2026-12-18T03:06:42.514Z">   valid until: 15 s, so the marker fades if we stop
  <point lat="40.4223568" lon="-86.9216188"  WGS84 degrees, 7 decimals (about 1 cm)
         hae="302.0"                         height above the WGS84 ELLIPSOID, meters
         ce="9999999.0" le="9999999.0"/>     horizontal/vertical error; 9999999 = unknown
  <detail>
    <contact callsign="uas-1"/>              the label on the map
    <track course="49.2" speed="15.00"/>     degrees true, meters per second
    <status battery="95"/>                   percent (ATAK convention)
    <remarks>SIMULATED: Sortie rehearsal, not a real aircraft</remarks>
  </detail>
</event>
```

`hae="302.0"` is the drone's 150 m route altitude + 185 m launch-area elevation − 33 m geoid
height (see Altitude). `ce`/`le` say "unknown" because Sortie doesn't model position error, and
claiming 0 m would be a lie a fusion engine would believe.

## Type mapping (`adapters/cot/mapping.py`)

Type strings were checked against the FreeTAKServer CoT type table (COTTypes.xml aligned to
MIL-STD-2525) and published TAK examples.

| Sortie → CoT | CoT type | Meaning |
|---|---|---|
| `TrackKind.FRIENDLY_UAS` | `a-f-A-M-F-Q` | friendly military fixed-wing UAV |
| `TrackKind.AIRCRAFT` | `a-n-A-C` | neutral civil aircraft. We don't know fixed vs rotary wing, so we don't claim `a-n-A-C-F` |
| `TrackKind.DETECTION` | `a-u-G` | unknown ground contact (e.g. a camera detection) |
| investigate task (out, browser demo) | `b-m-p-s-p-i` | spot-map point of interest, addressed with `<marti><dest callsign=…/>` |

| CoT → Sortie (`kind_for_type`) | Becomes |
|---|---|
| `a-f-A-…` or `a-a-A-…` with function `Q`/`q` at position 6 (`a-f-A-M-F-Q`, `a-f-A-M-H-Q`, `a-f-A-C-F-q`) | `FRIENDLY_UAS` |
| any other air atom `a-?-A…` (including a hostile drone `a-h-A-M-F-Q`: traffic to avoid, not ours) | `AIRCRAFT` |
| ground/sea atoms with affiliation `p u s h j k` (pending, unknown, suspect, hostile, joker, faker) | `DETECTION` |
| friendly or neutral ground units, and anything not starting with `a-` | refused (`CotError`) |
| `b-m-p-s-p-i` with exactly one `<marti><dest callsign>` | `Task(kind="investigate")` |

| `how` | Used for |
|---|---|
| `m-g` | real drone, GPS-derived (`track_to_cot` default) |
| `m-s` | **rehearsal output**: simulated |
| `h-e` | the browser's task (human-entered point) |

The brief said `how="m-g"`. The rehearsal deliberately sends `m-s` plus a SIMULATED remark,
because a simulated drone reported as GPS truth on a shared TAK network could mislead someone.
`track_to_cot` still defaults to `m-g` for real assets.

**Why `b-m-p-s-p-i` for tasks.** Any stock TAK client can drop a point of interest and send it
to one contact. No plugin and no custom `t-x-…` type is needed. The adapter's task type is
configurable (`CotSettings.task_type`), so a custom tasking type can replace it later.

## Altitude

CoT `hae` is height above the **WGS84 ellipsoid**. Sortie's `altM` is height above the launch
area (as in docs/day-07.md). `AltitudeReference` converts between them:

```
hae = altM + ground_elevation_m + geoid_undulation_m
```

| Setting | Env var | Default |
|---|---|---|
| launch-area elevation above mean sea level | `SORTIE_GROUND_ELEVATION_M` | `0` |
| geoid height N (ellipsoid relative to MSL) | `SORTIE_GEOID_UNDULATION_M` | `-33` (`GEOID_UNDULATION_KLAF_M`, EGM96 near Lafayette, IN) |

Near KLAF the ellipsoid sits about 33 m *above* sea level, so HAE = MSL − 33 m. Worldwide N runs
from about −106 to +85 m, so set it for your area. Ingested tracks are converted the other way.
Their `alt_m` lands on the same frame as Sortie's drones, so the two can be compared directly.
A ground contact with unknown `hae` sits at 0 (on the ground). An air track with unknown `hae`
is refused, because deconfliction can't use it.

## Transport options (`adapters/cot/transport.py`)

| `SORTIE_COT_URL` | What happens |
|---|---|
| unset | output off (the default) |
| `udp://239.2.3.1:6969` | **SA multicast**: the standard TAK situational-awareness group. ATAK/WinTAK on the same LAN show the drones with no server. Multicast TTL = 1 (`MULTICAST_TTL`), so packets never leave the local network segment |
| `udp://10.0.0.5:4242` | unicast UDP to one host (e.g. a TAK Server UDP input, or a test listener) |
| `tcp://takserver.local:8087` | plain TCP stream to TAK Server's default unencrypted CoT port. Connects on first send; after a failure it waits 5 s (`RECONNECT_AFTER_SEC`) before retrying, so a dead server can't stall playback |

Default ports are 6969 (udp) and 8087 (tcp). Anything other than `scheme://host[:port]` is
refused. IPv4 only. TLS (TAK's port 8089 with client certificates) is **not** implemented.

**Rate limit.** At most one event per drone per second of wall-clock time
(`PUBLISH_INTERVAL_SEC`). The limit holds whatever the playback speed is: at 50× the positions
jump further between updates, but the network load stays the same. In the loopback check below,
the server reported 76 sent, and the listener caught 76 (38 per drone) over the rehearsal.

**Receiving.** `CotAdapter.fetch_tracks()` and `poll_tasks()` first take whatever the
transport has buffered, without blocking (UDP datagrams; for TCP, a stream split at
`</event>`). Then:

- `fetch_tracks` returns the newest report per uid that was heard within 60 s
  (`TRACK_WINDOW_SEC`) and isn't past its `stale` time. An older event that arrives late never
  overwrites a newer one. Sortie's own uids, echoed back by multicast loopback, are ignored.
  At most 5000 tracks are kept.
- `poll_tasks` returns each task once (TAK re-sends; task uids are remembered). The queue is
  capped at 100 tasks. Tasks can be limited to known callsigns (`CotSettings.assets`).
- Malformed events are counted (`rejected_count`) and logged at debug level. They never raise
  into the caller.

The running server only **sends** CoT. It doesn't listen for incoming CoT on the network. In
the demo, tasks arrive through `/api/cot/ingest` (see below).

## Re-plan on task (`replan.py`, `replan_check.py`)

`insert_investigate(mission, task, next_index)` is pure and returns a new `Mission`:

- waypoints before the target keep their times;
- the target is reached at cruise speed (15 m/s) from the waypoint before it, **at that
  waypoint's altitude**. A CoT point says where the thing is (often on the ground), not how
  high to fly;
- every later waypoint shifts by the same extra time, so the rest of the route keeps its pace;
- refused if the drone has no route, or if the point is within the 20 m arrival radius of the
  waypoints on either side ("already flies over that point").

`next_waypoint_index(route, missionTSec)` picks the waypoint the drone is heading for at the
rehearsal clock, using the planned times. Before launch the index is 1; after the end, the
target is appended. `check_replan` then **simulates the whole new mission** (calm air, from
T+0). The re-plan is feasible only if the drone finishes (`complete`) and doesn't enter a
keep-out zone it wasn't already entering. Otherwise the reason is reported and the web app
leaves the plan unchanged.

**Design choice: re-plan is an API call; the rehearsal in progress doesn't change.** Changing
a running rehearsal would mean simulating forward from a mid-flight state (`engine.simulate`
always starts at T+0), then swapping the frame stream under the WebSocket while it plays. Both
are invasive changes to code that's tested and working. So a task updates the **plan**, verified
from T+0. The panel says "The plan is updated; rehearse again to fly it". The running rehearsal
keeps flying the old route until it ends. A drone that's already past the inserted point in the
real timeline is the gap this leaves.

## API

`GET /api/cot/status`

```json
{"enabled": true, "transport": "udp", "host": "239.2.3.1", "port": 6969, "multicast": true,
 "maxRateHz": 1.0, "sentCount": 76, "lastError": null, "configError": null}
```

`lastError` is the latest send failure (cleared after the next success). `configError` says why
the env settings were refused. When output is off, the transport fields are `null`.

`POST /api/cot/preview`, body `{"vehicle": {"assetId", "latDeg", "lonDeg", "altM", "headingDeg"?,
"speedMps"?, "batteryFrac"?}, "simulated"?: true}`. Response: `{"xml": "<?xml…", "uid":
"sortie-uas-1", "type": "a-f-A-M-F-Q"}`. `simulated: false` previews a real drone's report
(`how="m-g"`, no remark).

`POST /api/cot/ingest`, body `{"xml": "<event …>", "mission"?: {...}, "missionTSec"?: 0}`

```json
{"kind": "track", "event": {"uid", "type", "how", "time", "stale", "callsign"},
 "track": {"trackId", "kind", "latDeg", "lonDeg", "altM", "timeSec", "headingDeg", "speedMps",
           "batteryFrac"}}
{"kind": "task", "event": {...}, "task": {"taskId", "assetId", "kind": "investigate",
  "target": {"latDeg", "lonDeg"}, "remarks"},
 "replan": null | {"assetId", "insertedIndex", "addedDistanceM", "addedTimeSec",
  "route": {...Route}, "feasible", "outcome", "finishTSec", "batteryFrac", "reason"}}
```

`replan` is present only when a mission is sent with the request.

`POST /api/task`, body `{"task": {"taskId", "assetId", "kind": "investigate", "target":
{"latDeg", "lonDeg"}}, "mission": {...}, "missionTSec"?: 0}`. Response: `{"task", "replan"}`.
This is the vendor-neutral JSON way to send the same task. A Lattice adapter would call it.

Errors are `{"detail": "..."}`: **400** body isn't JSON; **422** bad XML or JSON, DTD/entities,
a stale event, an unsupported type, a task not addressed to exactly one asset, an unknown asset,
or an impossible re-plan; **500** server fault.

## Security

- **Hostile XML.** Incoming CoT is parsed with `defusedxml` and `forbid_dtd=True`, so a
  billion-laughs bomb or an external entity (`file:///etc/passwd`, SSRF) is refused before
  anything expands. Events over 64 KB are refused before parsing. Every attribute is checked:
  required fields, ranges (lat/lon, hae, course, speed, battery), no NaN or infinity,
  timezone-aware times, type/how codes against a strict pattern, ids up to 128 characters with
  no control characters, remarks up to 1000, and at most 16 destinations.
- **Output escaping.** Python builds XML only through `xml.etree`. The browser's task builder
  escapes all five XML special characters. Tests show a hostile asset id
  (`x"/><point lat="0`) stays a plain string and adds no markup.
- **CoT itself has no security.** UDP and plain TCP are unencrypted and unauthenticated. Anyone
  on the LAN can read Sortie's positions or inject events. Real deployments use TAK Server over
  TLS (8089) with client certificates, which isn't implemented here. Multicast TTL 1 keeps
  rehearsal traffic on the local segment. Output is off by default, and tests strip
  `SORTIE_COT_*` from the environment and use only fakes and 127.0.0.1.
- **Labeling.** Rehearsal events are `how="m-s"` with a SIMULATED remark.
- **Resource limits.** Track memory, the task queue, remembered task ids, datagrams per drain,
  and the TCP reassembly buffer are all bounded.

## See Sortie's drones in free tools (not installed here)

- **WinTAK** (Windows, free from tak.gov) or **ATAK-CIV** (Android, Google Play): on the same
  LAN, run Sortie with `SORTIE_COT_URL=udp://239.2.3.1:6969`. Both listen to SA multicast by
  default, so the drones show up as friendly UAV symbols labeled `uas-1`. They grey out 15 s
  after the rehearsal ends. TAK clients can also send a dropped point to a contact, which is
  the kind of event `/api/cot/ingest` accepts. The server doesn't listen on the network yet,
  though (see Not done), and these steps haven't been tried with a real client.
- **iTAK** (iOS) has no multicast on most networks, so connect it to a TAK Server instead.
- **FreeTAKServer** (open source, Python): run it, point Sortie at it with
  `SORTIE_COT_URL=tcp://<fts-host>:8087`, and connect any TAK client to the same server.

## What a Lattice adapter would add later

`adapters/base.py` already has the shape both systems share:

| `Adapter` method | CoT (done) | Lattice (blocked on org access) |
|---|---|---|
| `publish_tracks` | one `<event>` per track over UDP/TCP | publish **entities** (Lattice's live objects ≈ CoT events: id ≈ uid, ontology ≈ type, location, `expiry` ≈ stale) over gRPC/REST |
| `fetch_tracks` | heard events, deduped by uid, stale dropped | stream/query entities in an area |
| `poll_tasks` | `b-m-p-s-p-i` addressed by `<marti><dest>` | Lattice **Tasks** assigned to our assets, with status updates sent back (CoT has no acknowledgment) |

The Lattice SDK slots into `pyproject.toml`'s empty `lattice` extra. Incoming Lattice tasks
can reuse `insert_investigate` and `check_replan` unchanged, or call `POST /api/task`.

## Not done

- The server doesn't **listen** for CoT on the network yet. `CotAdapter.poll_tasks` works and
  is tested over loopback, but nothing in the server calls it. Tasks come in through
  `/api/cot/ingest` or `/api/task`.
- A task doesn't change a rehearsal already in progress (see Design choice).
- No TLS. No IPv6. TCP output reconnects on failure but buffers nothing while the server is down.
- Not tested against a real ATAK/WinTAK/TAK Server. Field names and types follow public
  references and examples.

## Tests

```bash
cd sim && uv run pytest   # codec, hostile XML, loopback UDP/TCP, adapter, re-plan, API, live output
cd web && npm test        # status/ingest parsers, task builder (shared fixture), formatting, API client
```

`sim/tests/fixtures/web-task.xml` is checked byte-for-byte against the TypeScript task builder
(`web/src/connect/taskCot.test.ts`) and parsed by Python (`test_cot_web_contract.py`), so the
two sides can't drift apart.

## Code map

| File | Role |
|---|---|
| `sim/src/sortie/adapters/cot/event.py` | `CotEvent`, `CotPoint`, `CotError`, text checks |
| `…/cot/mapping.py` | type and `how` constants, `kind_for_type`, `AltitudeReference` |
| `…/cot/encode.py` | `track_to_cot`, `investigate_task_to_cot`, `format_time` |
| `…/cot/decode.py` | `parse_event` (defusedxml), `event_to_track`, `event_to_task` |
| `…/cot/framing.py` | TCP stream → events |
| `…/cot/transport.py` | `Transport` protocol, URL parsing, `UdpTransport`, `TcpTransport` |
| `…/cot/adapter.py` | `CotAdapter` (the `Adapter` interface) |
| `sim/src/sortie/replan.py`, `replan_check.py` | pure re-plan; feasibility by simulation |
| `sim/src/sortie/cot_publisher.py` | env config, 1 Hz rate limit, rehearsal publisher |
| `sim/src/sortie/cot_request.py`, `cot_wire.py`, `cot_routes.py` | validation, JSON, endpoints |
| `sim/src/sortie/http_errors.py` | shared JSON body / error helpers (moved out of server.py) |
| `web/src/connect/` | status/ingest parsers, task builder, API client, hook, `ConnectPanel` |
