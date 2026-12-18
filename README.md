# Sortie

Vendor-neutral mission planning and faster-than-real-time rehearsal for multi-UAS operations.

Plan routes on a 3D globe, rehearse the mission at 10x+ speed under degraded conditions
(GPS loss, comms loss, attrition, wind), run Monte Carlo batches to estimate mission success,
deconflict against live air traffic in 4D, and exchange tracks and tasks with external C2
systems (Anduril Lattice, Cursor-on-Target) through one adapter interface.

> Personal project. Simulated and public data only.

## Layout

| Path | What |
|---|---|
| `web/` | React + TypeScript + CesiumJS planner and playback UI |
| `sim/` | Python rehearsal engine, Monte Carlo runner, deconfliction, adapters |
| `sim/src/sortie/adapters/` | `Adapter` interface plus one module per external system |

## Run

```bash
cp .env.example .env
make setup
make test
make web        # http://localhost:5173
make sim-server # in a second terminal: rehearsal server on :8000
```

Import `web/src/import/fixtures/sample-mission.kml`, click **Rehearse**, and watch the drones fly.
Under **Analyze**, pick conditions and click **Run 100 rehearsals** for a success rate with its
confidence interval, failure causes, and failure locations on the map.
Under **Airspace**, tick **Show live traffic** (OpenSky, or a clearly labeled recorded snapshot
when it's unavailable), click **Check conflicts**, and apply a suggested fix.
The engine also runs headless: `cd sim && uv run python -m sortie tests/fixtures/sample-mission.json`.

## Architecture

```
 KML/KMZ ─► web planner ──mission──► sim engine ──► Monte Carlo report
                ▲                        │
                └──── live tracks ◄──────┤
                                         ▼
                                Adapter interface
                       ┌─────────────┼──────────────┐
                    Lattice      Cursor-on-Target   OpenSky (ADS-B)
```

## Roadmap (14 days)

- [x] Day 1: repo, CI, 3D map, shared mission types
- [x] Day 2: KML/KMZ import and editing (spec: docs/day-02.md)
- [x] Days 3–4: multi-UAS kinematic sim at 10x+ speed, live playback over WebSocket (`make sim-server` + `make web`; spec: docs/day-04.md)
- [x] Days 5–6: failure injection (wind, GPS loss, comms loss, attrition), 100-run Monte Carlo with Wilson 95% interval, failure causes on the map (spec: docs/day-05.md)
- [x] Days 7–8: 4D deconfliction against live OpenSky traffic (recorded fallback), drone-vs-drone and keep-out checks, verified fixes (delay, altitude, detour) applied in one click (spec: docs/day-07.md)
- [ ] Day 9: Lattice adapter, publish entities
- [ ] Day 10: Lattice adapter, receive tasks and re-plan; ingest sandbox tracks
- [ ] Day 11: CoT adapter; ESP32-CAM detections over MQTT (stretch)
- [ ] Day 12: operator feedback session, changes logged here
- [ ] Day 13: docs, cleanup, Lattice-free public build
- [ ] Day 14: 90-second demo video
