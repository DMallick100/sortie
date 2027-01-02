# Simulated dead-reckoning validation

The simulated navigator propagates position at 10 Hz in local north/east metres. A compass heading of 0° points north and 90° points east. Each 0.1 s step adds the horizontal velocity inferred from airspeed and compass plus the stored wind estimate. The first valid GNSS update initializes the wind estimate from ground velocity minus inferred air velocity. Later valid GNSS updates smooth that residual with a 20 s time constant. Dead reckoning and automatic GNSS coasting freeze the estimate.

At launch the position is known and the stored wind is zero. With the always-DR policy, the navigator never learns wind. A policy that switches after valid GNSS has a prior position and wind estimate, so the cold-start baseline answers a different question. The navigator's wind estimate also absorbs some compass and airspeed error seen in the preceding flight segment.

## Analytical checks

The tests exercise the actual navigator and world tick:

- Four cardinal headings move 30 m in 20 ticks at 15 m/s. A 120-tick turn at 3° per tick closes, and its first 30 ticks match the analytic discrete circular arc.
- The local projection gives 1,111.95 m north per 0.01° latitude and 555.98 m east per 0.01° longitude at 60° latitude. The inverse projection recovers those coordinates.
- The navigator ignores a valid fix in explicit DR, coasts when GNSS validity drops, and resumes GNSS position updates and wind smoothing on reacquisition.
- The level, ideal-air-data world flies 900 m north in 60 s. A 4 m/s eastward wind leaves the cold DR estimate on the north line while truth moves 240 m east. On a level turning route in calm air, the DR estimate and true position agree within 6 cm at 40 s.

Two smaller simulator effects were reproduced on synthetic flights. In a calm climb with 15 m/s horizontal speed and 3 m/s vertical speed, the air sampler reports `sqrt(15² + 3²) = 15.297 m/s` with air-data errors set to zero. The navigator applies that speed horizontally, producing 2.97 m of error in 10 s. On a level route ending at 90 m, truth moved 1.5 m on the completion tick and DR advanced 0 m because the vehicle's terminal state had already set airspeed to zero. The level comparisons above use airborne samples. The optional `Episode.synthetic_horizontal_air_data=True` uses a synthetic horizontal sensor and preserves interval speed on a moving stop. Regression tests cover both corrections. This changes detector inputs during climbs, so it remains off for all reported experiments. Neither changes the truth-based definition of mission success.

## Normal-flight attribution

The diagnostic runs the production world on cold DR. For each recorded flight it recomputes each alternative estimate along the same flown trajectory, using the same sampled sensor plan and the same tick indices. This holds steering and waypoint decisions fixed and isolates the effect on the position estimate. Only flights with a sample at the stated horizon enter the paired summaries. Position error is Euclidean distance from the estimate to true local position at that one tick.

The wind terms are separate. The constant forecast wind moves the true aircraft. The sampled wind field perturbs air measurements through slow drift, fronts and gusts, and does not move the aircraft in this simulator. Supplying the true forecast vector adds precisely wind × elapsed time to each cold estimate. Removing sensor wind zeroes both the slow and gust arrays. Removing compass error zeroes its bias, wander and read noise. Removing airspeed error neutralizes scale, offset, read noise and the projected angle-of-attack correction, leaving the vertical-speed calculation in place. Trim sideslip and turn skid have a separate row. The ideal reference integrates the configured true horizontal speed and heading plus the constant forecast, so it also avoids putting vertical speed into the horizontal estimate.

Each ablation changes a vector before its magnitude is measured. Effects can offset one another and the paired median reductions cannot be added. A GNSS warm-up replay is corroboration for the distinction between cold and warm DR. Its 60 s DR window starts 30 s later in the flight.

### Measured offsets

For the first 30 normal pilot seeds (2,002,000,000–2,002,000,029), all 30 cold DR flights had a 60 s sample. Their median position offset was **354.09 m**. The normal-flight policy replay independently recovered the same value. The table holds the actual cold trajectory fixed for each variant. Positive paired reductions indicate less error within the same flight before taking the median.

| Change to estimate | Median 60 s error | Median paired reduction | Improved |
| --- | ---: | ---: | ---: |
| Full cold DR | 354.09 m | — | — |
| Supply true constant forecast wind | 153.84 m | +162.39 m | 26/30 |
| Remove sensor wind field | 327.01 m | +15.48 m | 19/30 |
| Remove compass error | 335.33 m | −1.82 m | 15/30 |
| Remove airspeed error | 375.50 m | −4.71 m | 12/30 |
| Remove trim sideslip and skid | 370.37 m | −1.75 m | 13/30 |
| Ideal horizontal air data and true constant forecast wind | 0.013 m | +354.07 m | 30/30 |

The missing constant wind had the largest single effect. Compass and airspeed each changed individual estimates, with reductions on some runs and increases on others when removing them. On seeds 0–29, three runs encountered a zone before 60 s. The other 27 had a 345.39 m cold DR median. Supplying constant forecast wind reduced the median paired error by 144.41 m (24/27 improved). The paired median reductions from removing the sensor wind field, compass error and airspeed error were 14.48 m, 12.24 m and 1.48 m.

For the normal pilot cohort, 30 s of GNSS followed by 60 s of DR gave a median offset of 184.44 m at flight time 90 s (30/30 samples). GNSS warm-up updates the starting position and wind, changes trajectory and shifts the DR window along the route. The fixed-trajectory ablations above isolate sensor terms.

## Scoring and matching

The two-action environment lets policies select GNSS or DR and otherwise follow the same route. It scores success when the vehicle completes the route with zero missed waypoints and no earlier termination. A waypoint capture uses the estimated state and counts a miss when the true horizontal position is over 100 m from the waypoint. The 20 m arrival radius and turn-circle fallback determine capture. Zone entry is checked against truth at every simulation tick and takes priority over completion. The environment also terminates on depleted battery or more than 1,500 m off route and has a time limit.

Episode reward adds true route-progress shaping, a cross-track cost by decision step, a mode switch cost and terminal terms. A successful completion gets +10, a zone entry gets −20, and battery depletion or getting lost gives −15. The initial previous action is GNSS, so always-DR pays one 0.05 switch cost at launch. Endpoint error is distance to the last waypoint for completed flights. The archive uses zero as the placeholder for endpoint error on the other two-action outcomes. Do not average that field across completed and failed flights as a navigation accuracy measure. Success, error, reward and abort outcomes answer different questions.

A valid pilot pair uses the same split and requested episode seed, with the same sampler, simulator, detector and scoring code. It shares route, zones, wind, endurance and pre-drawn sensor processes, including any deterministic route redraw. Each policy may change the trajectory, the measurements generated from that trajectory and the time at which the episode ends. Pair outcomes and total reward at the episode level. Compare per-tick position errors at a common elapsed time and show sample counts when censoring early exits. The same seed used with another configuration gives a different experiment, and the three PPO training seeds use the same evaluation flights. Treat those as three policy fits on a shared test set.

### Archived pilot and replay

The baseline archive has 900 unique rows, with three policies evaluated on the same 100 episode keys per split. Each saved PPO policy has one row per key, and scenario labels match on every pair. The baseline archive SHA-256 is `9a6b2a632b9ceb03881601939026fbc6076f018925b56c95915a0fbece60de57`.

| Policy | Mixed successes | Shifted successes | Normal successes | Total successes |
| --- | ---: | ---: | ---: | ---: |
| Always GNSS | 57 | 59 | 100 | 216/300 |
| Always DR | 1 | 0 | 1 | **2/300** |
| DR while alarmed | 54 | 53 | 100 | 207/300 |
| PPO seed 11 | 54 | 52 | 95 | 201/300 |
| PPO seed 22 | 52 | 48 | 92 | 192/300 |
| PPO seed 33 | 57 | 50 | 98 | 205/300 |

Always DR's one mixed success was on a flight that always GNSS failed. In the normal split both succeeded on the same one flight. The 60 replayed normal baseline rows (30 seeds × two policies) matched all saved fields, including outcome, final error and reward, with a 0.000001 absolute tolerance for floats. Mixed and shifted results were counted from existing records. All new flight simulations used the normal preset.

For the original PPO entry point, the existing `response_pilot/baseline`, `response_pilot/11`, `response_pilot/22` and `response_pilot/33` directories cause writes to the same destinations to fail at creation. A fresh output destination is required. The existing Mac Pro environment loaded the seed-0 detector, replayed the two-action environment and loaded all three saved PPO checkpoints. Each checkpoint accepted the 37-feature observation and returned a valid action on the same normal launch observation. Training was outside this validation.

## Reproduction

The original run reproduced both discrepancies. The integrated simulator suite passed 587 tests with the opt-in cases included. Ruff lint and format checks passed for the diagnostics and tests.

From the worktree root with the existing Python environments:

```bash
PYTHONPATH=sim/src sim/.venv/bin/python -m pytest -o addopts='' sim/tests/test_nav_validation.py
PYTHONPATH=sim/src ml/.venv/bin/python sim/scripts/nav_validation.py
PYTHONPATH=sim/src ml/.venv/bin/python sim/scripts/nav_validation.py --first-seed 2002000000
PYTHONPATH=sim/src:ml/src ml/.venv/bin/python sim/scripts/nav_validation_scores.py \
  /path/to/sortie-ml-data --ppo-job 11 --ppo-job 22 --ppo-job 33 --normal-replay 30
```

The score audit reads saved JSONL traces and verifies unique, complete match keys. Its optional replay uses the saved detector and runs only normal episodes. The archived Round-2 detector pickle must be the project's own artifact.
