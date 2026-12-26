# Day 4: watch the drones fly

<sub>[README](../README.md) · previous: [day-02](day-02.md) · next: [day-05](day-05.md)</sub>

Goal: click **Rehearse** and see every drone fly its route on the 3D map, at 1×, 10×, or 50×,
with pause, resume, and stop.

## How to run

```bash
make sim-server   # terminal 1: Python rehearsal server on http://localhost:8000
make web          # terminal 2: http://localhost:5173
```

Import `web/src/import/fixtures/sample-mission.kml`, click **Rehearse**. If the server isn't
running, the panel says `Start the simulator: make sim-server`.

## Architecture

```
 browser (React)                         Vite dev server            Python (FastAPI + uvicorn)
 useRehearsal ──ws://same-origin/ws/rehearse──► proxy (ws: true) ──► server.py
      ▲                                                                │ parse_start (protocol.py)
      │ parseServerMessage (messages.ts)                               │ simulate() in a thread
      │ rehearsalReducer (rehearsalState.ts)                           │ stream_frames (streaming.py)
      ▼                                                                │   pacing rules (playback.py)
 MissionMap: routes in viewer.entities,                                │   dicts (wire.py)
             drones in their own CustomDataSource ◄──── frames ────────┘
```

- The whole mission is simulated first (it takes milliseconds), then **played back**: the server
  waits `(next frame time − this frame time) ÷ speed` between frames.
- At most 20 messages a second: at high speed the server skips frames
  (`next_frame_index` in `playback.py`). The final frame is never skipped.
- Control messages arrive on a background task and go into an `asyncio.Queue`; the playback
  loop applies them between frames through a pure reducer (`apply_command`), so state is never
  mutated. A command also cuts the current wait short, so pause/stop feel instant.
- Drones are moved in place each frame; the routes are never redrawn.

## Message protocol (JSON text over one WebSocket per rehearsal)

Client → server:

| Message | When |
|---|---|
| `{"type":"start","mission":{...Mission JSON...},"speed":10}` | first message, exactly once |
| `{"type":"pause"}` / `{"type":"resume"}` | while streaming |
| `{"type":"speed","speed":50}` | while streaming; 0.1 to 1000 |
| `{"type":"stop"}` | ends the stream; the server closes the socket, no `done` |

Server → client:

| Message | Meaning |
|---|---|
| `{"type":"frame","tSec":12.5,"vehicles":[{"assetId","latDeg","lonDeg","altM","headingDeg","speedMps","batteryFrac","status"}]}` | one snapshot; `status` is `flying`, `complete`, or `battery_depleted` |
| `{"type":"done","tSec":357.5,"summary":[{"assetId","status","distanceFlownM","batteryFrac"}]}` | after the final frame; then the server closes |
| `{"type":"error","message":"..."}` | bad start or control message, or a server fault; then the server closes |

Routes with fewer than 2 waypoints are dropped by the web app before sending (the server
rejects them). Missions with no routes or duplicate asset ids get an `error`.

## Tests

```bash
cd sim && uv run pytest        # wire, protocol, pacing, streaming loop, WebSocket server
cd web && npm test             # parseServerMessage, rehearsal reducer, flyable routes, formatting
```

The server takes its `sleep` function as a parameter (`create_app(sleep=...)`), so tests play a
whole mission back instantly.
