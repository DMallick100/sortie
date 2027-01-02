# Sortie | Does switching navigation sources help?

January 1, 2027 · Offline simulation only · Experiments based on `8629599`

**No learned configuration beat the GNSS-first baseline on average.** Keep that baseline for comparison. With the Stage 2 candidate, Tanh with the original switching penalty was the most consistent PPO configuration. SiLU produced the best two individual results, but its third fit lost 65 missions relative to GNSS-first.

## What was compared

The detector estimates whether a sensor window looks normal or anomalous. The policy chooses once per second between accepting a valid GNSS fix and propagating a position from compass, airspeed and stored wind. GNSS-first automatically coasts when a fix is invalid. Alarm switching uses dead reckoning during alarms and for ten quiet seconds afterward. Always-DR starts at launch without a learned wind estimate. PPO learns which of these two sensor modes to use; it does not learn the position estimator itself.

A success requires completion without a waypoint miss or prior termination. A capture over 100 m from the true target counts as a miss. All policies see the same 300 requested episode keys: 100 normal, 100 mixed, 100 shifted. Routes and initial conditions are paired; actions can change the subsequent trajectory. Three training seeds are three fits, not three independent flight sets.

## Stage 2: detector benchmark

The [detector benchmark](defensive-detector.md) details five-seed comparisons under fixed benign sensor faults. At the same 0.98 threshold, clean simulated macro F1 fell from 0.587 to 0.529 and combined-fault F1 from 0.482 to 0.452. Combined-fault false alarms fell from 0.98 to 0.15 per hour. Fewer alarms did not imply better discrimination. Across 33 reused assumed-normal real flights (4.21 h), false alarms per hour were 9.5 vs 9.2 at the common threshold and 7.4 vs 13.4 with validation calibration. These logs do not measure real interference detection. Retain v2 as reference; the retrained detector is an experimental comparison only.

## Navigation checks

[Validation details](nav-validation.md). All 60 normal-flight replay rows matched the archive. Cold DR had a median 354.09 m position error at 60 s across 30 normal flights. Adding true constant wind to the estimate on those same trajectories reduced the median error to 153.84 m; 26/30 improved. This uses simulator truth, not a usable policy input. The original simulator was held fixed, including known climb-speed projection and terminal-tick discrepancies. The 2/300 cold-DR result should not be generalized to a brief fallback after GNSS initialization.

## Stage 3: paired outcomes

Stage 3A used v2 detector seed 0; 3B used the retrained detector seed 4 selected on validation, threshold 0.96. This changes both the fitted detector and its decision rule. The comparison is not an isolated causal estimate of data augmentation. PPO used two 64-unit hidden layers per network, 1,024-step rollouts, 131,072 training steps per fit and deterministic evaluation. Stage 3B varied either the hidden activation or the 0.05 switching cost, never both. Evaluation always used the original scoring rule.

| Policy | Successes per 300 (seeds 11 / 22 / 33) | Mean success | Zone entries by seed |
|---|---:|---:|---:|
| GNSS-first, either detector | 216 | 72.0% | 14 |
| Alarm switching, either detector | 207 | 69.0% | 13 |
| Cold DR, either detector | 2 | 0.7% | 57 |
| 3A Tanh | 201 / 192 / 205 | 66.4% | 14 / 22 / 15 |
| 3B Tanh | 216 / 216 / 212 | 71.6% | 14 / 14 / 14 |
| 3B Tanh without switching cost | 207 / 72 / 205 | 53.8% | 13 / 26 / 14 |
| 3B ReLU | 201 / 162 / 216 | 64.3% | 17 / 23 / 14 |
| 3B GELU | 215 / 91 / 215 | 57.9% | 14 / 34 / 14 |
| 3B SiLU | 218 / 151 / 218 | 65.2% | 15 / 22 / 14 |

Stage 3B success rates by split, averaging three fits (300 policy-flight observations per column, 100 distinct cases):

| Configuration | Normal | Mixed | Shifted |
|---|---:|---:|---:|
| GNSS-first | 100% | 57% | 59% |
| Tanh | 99.0% | 56.7% | 59.0% |
| No switching cost | 72.3% | 42.0% | 47.0% |
| ReLU | 90.0% | 49.0% | 54.0% |
| GELU | 79.7% | 47.0% | 47.0% |
| SiLU | 92.3% | 53.0% | 50.3% |

Tanh 11 and 22 matched every GNSS-first outcome; that does not mean their actions were identical. Tanh 33 lost four successes and gained none. SiLU 11 and 33 each gained two successes and lost none, but seed 11 also had an extra zone entry. Seed 22 performed worst in every alternative arm, including on normal flights. Removing the switching cost reduced success in all three matched fits, by 9, 144 and 7 missions respectively. The mean decline of 17.8 percentage points is dominated by one fit. This only tests one reward change. It does not establish the optimal penalty or why that fit failed.

## Audit trail and interpretation

Mac Pro: `~/sortie-ml-data/response_pilot` (1,800 rows) and `~/sortie-ml-data/response_today` (5,400 rows). For each Stage 3B arm and seed, `manifest.json` fingerprints the detector and records the settings, `final.zip` stores the PPO fit, and `episodes.jsonl` contains the per-flight results. Baselines have no trained policy. All 15 Stage 3B final archives passed ZIP integrity checks; all detector hashes matched. The 15 training logs recorded 131,072 steps each. Count `outcome == "success"` per policy, pairing on `(split, episode_seed, scenario)`. Never average endpoint-error placeholders from terminated flights as valid distances.

The trained pickles, PPO archives and raw data are not included. Reproduce from `ml/` on a training machine with the same locked environment, using a **new** output directory and only trusted local model files:

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
d="$HOME/sortie-ml-data"
model="$d/defensive_today/results/seed_4"
out="$d/response_replication"
.venv/bin/python -m sortie_ml.response.comparison "$model" "$out" baseline 11
for arm in control no_switch_cost relu gelu silu; do
  for seed in 11 22 33; do
    .venv/bin/python -m sortie_ml.response.comparison "$model" "$out" "$arm" "$seed" || exit 1
  done
done
```

The first benchmark is exploratory: its cases have been seen repeatedly. The [decision audit](decision-audit.md) covers those original cases only. No aircraft deployment or field validation was performed.

## Independent replication — January 1, 22:57 Pacific

**Neither activation reliably improved on GNSS-first.** The earlier apparent stability advantage for Tanh did not hold. The five paired training seeds below used a frozen copy of the original simulator (not the experimental navigation corrections), the same Stage 3B detector at 0.96, the original switch cost and 131,072 steps each. The Mac Pro archive `~/sortie-ml-data/stability_jan01` contains the source snapshot and `results/`. In the reproduction recipe above use the current comparison runner (which selects the cohort automatically), seeds 41, 53, 67, 79 and 97, arms control and silu, baseline 41, and a new output path. The evaluation seed base changed to 2,100,000,000, with offsets 0, 1,000,000 and 2,000,000 for mixed, shifted and normal respectively, 100 consecutive cases each. All 3,900 rows share 300 cases across 13 policies. All ten final archives passed integrity checks, manifests matched the detector files and the flight keys and scenarios matched across policies.

| Fit | Successes / 300 | Mixed / shifted / normal | Gained / lost vs GNSS-first | Zone entries |
|---|---:|---:|---:|---:|
| GNSS-first | 229 | 67 / 62 / 100 | 0 / 0 | 10 |
| Alarm switching | 218 | 62 / 56 / 100 | 1 / 12 | 11 |
| Cold DR | 0 | 0 / 0 / 0 | 0 / 229 | 69 |
| Tanh 41 | 203 | 56 / 61 / 86 | 0 / 26 | 10 |
| Tanh 53 | 227 | 67 / 61 / 99 | 0 / 2 | 10 |
| Tanh 67 | 227 | 67 / 60 / 100 | 1 / 3 | 10 |
| Tanh 79 | 229 | 68 / 61 / 100 | 3 / 3 | 9 |
| Tanh 97 | 101 | 38 / 12 / 51 | 4 / 132 | 17 |
| SiLU 41 | 221 | 65 / 60 / 96 | 0 / 8 | 10 |
| SiLU 53 | 229 | 67 / 62 / 100 | 0 / 0 | 10 |
| SiLU 67 | 81 | 27 / 24 / 30 | 3 / 151 | 39 |
| SiLU 79 | 227 | 66 / 62 / 99 | 0 / 2 | 10 |
| SiLU 97 | 228 | 66 / 62 / 100 | 0 / 1 | 10 |

Tanh and SiLU averaged 65.80% and 65.73%, both with a 75.67% median. Across-fit sample standard deviations were 18.31 and 21.68 percentage points. One success separates their totals across five fits, not evidence of a winner. Both had a severe low outlier, on different seeds. GNSS-first achieved 76.33% on this set, versus 72% on the old set; compare policies within sets. Two fits tied its success count, none exceeded it. The new summaries do not contain action histories. The earlier SiLU 22 behavior cannot be attributed to Tanh 97 or SiLU 67 without replay.
