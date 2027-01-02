# Sortie

[![CI](https://github.com/DMallick100/sortie/actions/workflows/ci.yml/badge.svg)](https://github.com/DMallick100/sortie/actions/workflows/ci.yml)

**Plan a multi-drone mission on a 3D globe, rehearse it faster than real time under contested
conditions, deconflict it in 4D against live manned traffic, and speak Cursor-on-Target to
other C2 systems.**

![Purdue demo: three conflicts found, each with verified one-click fixes](docs/images/conflicts.png)

> Personal project. Simulated and public data only. Every rehearsal output is labeled as
> simulated, and recorded traffic is never presented as live.

## What it does

| Job | What Sortie does |
|---|---|
| **Plan** | Import KML/KMZ routes and keep-out zones, then add or delete waypoints by clicking the globe. |
| **Rehearse** | Fly every drone at 1×, 10× or 50× over a WebSocket, then run 100 Monte Carlo rehearsals under GPS loss, comms loss, wind and attrition for a success rate with a 95% interval. |
| **Deconflict** | Check drone vs manned aircraft (live OpenSky ADS-B), drone vs drone and drone vs zone in 4D. Each conflict comes with fixes (delay, altitude, detour) that the server has re-simulated and verified. |
| **Connect** | Publish rehearsing drones as Cursor-on-Target over UDP multicast or TCP, take CoT investigate tasks, and re-plan around them. Every external system goes through one `Adapter` interface. |

**Plan:** the Purdue sample with four routes and two keep-out zones.
![Planning view](docs/images/planning.png)

**Rehearse:** drones mid-flight at 10×, then 100 contested runs with failure causes and their locations.
![Rehearsal mid-flight](docs/images/rehearsal.png)
![Monte Carlo result](docs/images/montecarlo.png)

**Deconflict:** after applying two suggested fixes there are no conflicts, and nominal success goes from 0% to 100%. Live traffic follows the camera and hides parked aircraft by default.
![Conflicts fixed, 100% nominal success](docs/images/fixed.png)
![Live traffic, airborne only](docs/images/traffic.png)

**Connect:** the exact CoT XML a drone sends (`how="m-s"`, machine-simulated, with a SIMULATED remark).
![Cursor-on-Target preview](docs/images/connect.png)

## Architecture

```mermaid
flowchart LR
  subgraph Browser["web/ (React 19 + TypeScript + CesiumJS)"]
    UI["Planner, playback and panels<br/>KML/KMZ import, immutable mission edits"]
  end

  subgraph Sim["sim/ (Python, FastAPI)"]
    WS["WS /ws/rehearse<br/>kinematic sim, paced playback"]
    AN["POST /api/analyze<br/>Monte Carlo + Wilson interval"]
    DC["POST /api/deconflict<br/>4D conflicts + verified fixes"]
    TR["GET /api/traffic<br/>bbox cache, credit meter"]
    COT["/api/cot/* and POST /api/task<br/>CoT preview, task ingest, verified re-plan"]
    AD{{"Adapter interface"}}
  end

  OS[("OpenSky Network<br/>ADS-B REST")]
  TAK[("TAK / ATAK / WinTAK<br/>CoT over UDP or TCP")]
  LAT[("Anduril Lattice<br/>planned")]

  UI <-->|"Vite proxy: WebSocket + JSON"| WS
  UI <--> AN
  UI <--> DC
  UI <--> TR
  UI <--> COT
  TR --> OS
  DC --> OS
  WS -->|"1 Hz tracks while rehearsing"| AD
  AD -->|"CotAdapter"| TAK
  AD -.->|"adapter not written yet"| LAT
```

The browser only talks to its own origin; the Vite dev server forwards `/api` and the WebSocket
to the sim server, so there is no CORS to configure. If OpenSky is unreachable or rate-limited,
the server answers with a recorded snapshot labeled **RECORDED**.

## Quick start

Prerequisites: Node 22+, Python 3.11+, [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/DMallick100/sortie.git && cd sortie
make setup        # npm ci (also copies Cesium assets) + uv sync
make sim-server   # terminal 1: rehearsal server on http://localhost:8000
make web          # terminal 2: http://localhost:5173
```

Open http://localhost:5173 and click **Import KML/KMZ** to load `samples/purdue-demo.kml`.
No `.env` is needed: the map uses OpenStreetMap tiles and OpenSky is queried anonymously.
Copy `.env.example` to `.env` only for the optional settings (Cesium ion token, CoT output).

Ports already taken? Use `make sim-server SIM_PORT=8019` and `make web SIM_PORT=8019 WEB_PORT=5199`.
The engine also runs headless: `cd sim && uv run python -m sortie tests/fixtures/sample-mission.json`.

## 90-second demo walkthrough (Purdue sample)

1. **Import** `samples/purdue-demo.kml`: four drones around campus and two keep-out zones (a stadium TFR and a hospital heliport).
2. **Rehearse** at 10×: the drones fly their routes live on the globe.
3. **Analyze**, choose *Nominal (no failures)*, then **Run 100 rehearsals**: **0%** success, because `stadium-overwatch` flies through the stadium zone.
4. **Airspace**: set ground elevation to `185` (about Lafayette's elevation in meters), then **Check conflicts**: **3 conflicts**. `stadium-overwatch` enters `ross-ade-tfr`, and two pairs of drones pass under 30 m apart.
5. **Apply: Detour stadium-overwatch around ross-ade-tfr** and check again. One conflict is left, so **Apply: Delay recon-north launch 30 s**. Result: "No conflicts".
6. **Run 100 rehearsals** on *Nominal* again: **100%** success (95% CI 96–100%). Try *Contested* to see GPS and comms losses on the map.
7. Tick **Show live traffic**: real aircraft around the camera, parked ones hidden ("8 airborne (+5 on ground hidden)").
8. **Connect → Preview CoT** shows the XML a TAK client would receive.

The aircraft are live, so on rare occasions an extra aircraft conflict can appear in step 4.

## Tech stack

- **Web:** React 19, TypeScript 7, Vite 8, CesiumJS 1.148, fflate (KMZ), Vitest, oxlint
- **Sim:** Python 3.11+, FastAPI, uvicorn (WebSocket), httpx (OpenSky), defusedxml (hostile CoT XML), pytest, ruff, uv
- **CI:** GitHub Actions on every push and PR, running lint and tests for the web, sim and ml packages, plus the web production build

## Testing

| Suite | Count | Command |
|---|---|---|
| Web (Vitest) | 202 tests in 24 files | `cd web && npm test` |
| Sim (pytest) | 587 tests, 98% line coverage (80% enforced) | `cd sim && uv run pytest` |
| ML (pytest) | 78 tests: mission split, metrics, model smoke training, PX4 log mapping | `cd ml && uv run pytest` |

`make test` runs both. `make lint` type-checks and runs oxlint, ruff and ruff format. `make check`
runs lint, tests and the production build. Some tests only exist to fail loudly: hostile CoT XML
(entity expansion, oversized payloads), loopback UDP/TCP CoT, the OpenSky fallback on timeout or
429, and a CoT fixture shared by the web and Python tests so both sides agree on the wire format.

## Design decisions

- **Immutability.** Missions are never mutated. Every edit, fix or re-plan returns a new mission, and results (analysis, conflicts) belong to the mission object they were computed for, so stale results disappear by themselves. Python domain types are frozen dataclasses.
- **Vendor-neutral `Adapter`.** `publish_tracks`, `fetch_tracks` and `poll_tasks` (`sim/src/sortie/adapters/base.py`). Cursor-on-Target implements it today; Lattice is meant to slot in beside it without changes to the sim.
- **Validation at boundaries.** KML, WebSocket messages, every API body, OpenSky rows and incoming CoT are parsed into typed values at the edge, with readable 4xx errors instead of crashes deeper in.
- **Verified fixes, not guesses.** Each suggested fix is swapped into a copy of the mission, re-simulated and re-checked against every aircraft, drone and zone before it's offered.
- **Honest data labeling.** Traffic is **LIVE** (with snapshot time) or **RECORDED** (with its real capture time and the reason). OpenSky credit use is shown as an estimate. CoT from rehearsals is `how="m-s"` (machine-simulated, not `m-g` GPS) with a SIMULATED remark.

## Limitations

- Kinematic point-mass model: turn radius and climb rate, but not Dubins paths, terrain or wind-corrected headings (a crosswind curves the track).
- Aircraft are predicted at constant velocity from their last report; conflicts minutes out are hints, not forecasts. Barometric altitude isn't corrected for the day's pressure.
- Mission altitudes are above the launch area, and ground elevation is one number you enter (no terrain model).
- Anonymous OpenSky is limited to 400 credits a day; the recorded fallback only covers Lafayette, IN.
- CoT: send-only on the network (tasks come in through `/api/cot/ingest` or `/api/task`), no TLS, IPv4 only, and not yet tested against a real ATAK/WinTAK/TAK Server.
- No Lattice adapter yet, no authentication, and the dev servers are meant for local use only.

## Roadmap

- [ ] Lattice adapter: waiting on organizational sandbox access; the `Adapter` interface and `POST /api/task` are ready for it
- [ ] Operator feedback session, with the changes logged here
- [ ] Listen for CoT tasks on the network (`CotAdapter.poll_tasks` already works over loopback)
- [ ] Dubins paths, terrain-aware altitudes, wind-corrected headings

## Build log

Each step has a spec with its design notes, assumptions and API:

- [Day 2: KML/KMZ import and editing](docs/day-02.md)
- [Days 3–4: sim engine and live WebSocket playback](docs/day-04.md)
- [Days 5–6: failure injection and Monte Carlo](docs/day-05.md)
- [Days 7–8: 4D deconfliction, live traffic, verified fixes](docs/day-07.md)
- [Day 9: Cursor-on-Target adapter and the Lattice path](docs/day-09.md)
- [Nav detector: GNSS jamming/spoofing detection on a simulated sensor layer (milestone 1), then round 2: a multi-constellation receiver and air-data model calibrated to real PX4 logs, five seeds with confidence intervals, and false alarms on fresh real flights](docs/nav-detector.md)

### Offline navigation experiments

- [Detector robustness under sensor faults](docs/defensive-detector.md)
- [Navigation validation and opt-in synthetic corrections](docs/nav-validation.md)
- [PPO vs. conventional rules, including independent replication](docs/rl-response.md)
- [Replay of policy decisions](docs/decision-audit.md)

Neither learned configuration consistently beat GNSS-first in the replication. These are simulator results, not flight validation. The historical experiments use the default sensor model. Raw logs, training datasets and local Python pickles are not distributed.

## License

[MIT](LICENSE)
