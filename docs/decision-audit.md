# Sortie | What the archived policies actually did

January 1, 2027 · Offline replay only · Companion to [rl-response.md](rl-response.md)

The six control (Tanh) and SiLU models were replayed on the same 300 evaluation cases, beside GNSS-first. **All 2,100 replayed results match the archive exactly**, on every recorded field. No retraining and no new cases.

## Findings

- **Five of the six models rarely choose dead reckoning (DR).** They choose it in 0.7% to 5.7% of decisions. SiLU 22 chooses it in 43.8%.
- **Most flights of five models navigate exactly as GNSS-first does.** If DR is never chosen while the GNSS fix is valid, navigation is the same, because GNSS-first already coasts on an invalid fix. This holds for 238 to 297 of 300 flights for five models, and only 8 for SiLU 22. Those flights had the same outcome, duration, tick count and position errors as GNSS-first.
- **Some DR choices change nothing.** Control 11's 340 DR decisions in the shifted split (335.9 s flown) all fell while GNSS was already invalid.
- **All 65 of SiLU 22's lost successes involve DR chosen on a valid fix** (at least 4.7 s, median 87 s per lost flight). In 54 of the 65, no alarm was active at any decision. It gained no successes. This does not show why that fit learned the behaviour.
- **Control seldom chooses DR during an alarm:** 6, 32 and 5 decisions (seeds 11 / 22 / 33). SiLU did so in 759, 857 and 904. For SiLU 33 that is 904 of its 918 DR choices.

## Per model (300 flights each)

Seconds are summed over all flights. "DR, valid fix" is the only column where navigation differs from what GNSS-first would do at that tick.

| Policy | Successes | Gained / lost vs GNSS-first | Flights choosing DR | DR decisions | Switches (total / max per flight) | DR, valid fix (s) | DR, invalid fix (s) | Automatic fallback (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GNSS-first | 216 | | 0 | 0 | 0 / 0 | 0 | 0 | 2042.3 |
| Control 11 | 216 | 0 / 0 | 17 | 409 | 22 / 4 | 46.1 | 357.3 | 1685.0 |
| Control 22 | 216 | 0 / 0 | 78 | 3,158 | 162 / 8 | 1807.4 | 1342.7 | 699.4 |
| Control 33 | 212 | 0 / 4 | 48 | 1,533 | 102 / 6 | 1250.4 | 276.7 | 1764.5 |
| SiLU 11 | 218 | 2 / 0 | 45 | 1,230 | 120 / 11 | 1120.0 | 104.8 | 1938.1 |
| SiLU 22 | 151 | 0 / 65 | 294 | 24,482 | 1,437 / 20 | 23099.6 | 1338.6 | 701.8 |
| SiLU 33 | 218 | 2 / 0 | 47 | 918 | 207 / 21 | 903.3 | 3.9 | 2038.8 |

Each model made about 55,000 one-second decisions. The median flight has zero switches for every model except SiLU 22 (median 4).

## Changed outcomes

- **Control 11 and 22:** none.
- **Control 33:** four GNSS-first successes became missed waypoints (one mixed, three normal).
- **SiLU 11:** two gains (one mixed, one shifted, both spoofing). Two missed-waypoint flights became zone entries and one zone entry became a success, so zone entries rose from 14 to 15.
- **SiLU 33:** two gains, both mixed spoofing flights.
- **SiLU 22:** 70 outcomes changed: 65 lost successes (normal 23, mixed 15, shifted 27) and 5 missed-waypoint flights that became zone entries. Zone entries were 22.

## Definitions

- A **decision** is one second. A **tick** is 0.1 s.
- **Automatic fallback:** the policy chose GNSS but the fix was invalid, so the navigator coasted.
- **Switches:** changes of the chosen action, counting from the initial GNSS state. Fallback toggles are not counted (they are saved as `nav_source_switches`).
- **During an alarm:** the alarm the policy observed when it chose, which is the detector output of the previous second.
- Each flight also records decisions and DR choices while an attack was truly active. That uses simulator truth, which no policy sees.

## Limits

These 300 cases have been looked at repeatedly, so this is exploratory. The alarm and attack counts are separate totals; their overlap was not saved, so this audit says nothing about detector accuracy. Identical flights were checked on summary fields, not on the full path.

## Reproduce

Data: `~/sortie-ml-data/decision_audit/<arm>/<seed>/flights.jsonl` on the Mac Pro. The script reads `response_today` and `defensive_today/results/seed_4`, checks the detector hashes against each manifest, and refuses an existing output folder, so use a new one to rerun. The archived inputs are not distributed. From `ml/` on a machine with trusted local artifacts:

```bash
out="$HOME/sortie-ml-data/decision_audit_rerun"
.venv/bin/python scripts/audit_decisions.py replay "$HOME/sortie-ml-data" "$out"
.venv/bin/python scripts/audit_decisions.py summarize "$out"
```

The run used one process with every BLAS and torch thread limit set to 1, and took 115 minutes. Tests: `pytest tests/test_audit_decisions.py --no-cov` (6 tests; `--no-cov` skips the project-wide coverage gate, which one file cannot meet).
