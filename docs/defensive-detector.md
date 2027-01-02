# Defensive Stage 2: retraining `gbm_px4` with benign sensor faults

**Result: keep the frozen v2 detector.** Adding benign faults to the training data did not give a
better detector. At the same alarm threshold it raises fewer false alarms in faulted simulation
but catches less, especially on the shifted (OOD) world, and on real logs it shows no measurable
difference. At its own validation-calibrated threshold it raises more false alarms on real logs.

## What was run

- **Models:** frozen v2 `gbm_px4` (seeds 0-4) against a retrain with the same features,
  hyper-parameters, seeds, mission split and 150,000-window budget. Only the training mix
  changed: 75,000 clean windows and 75,000 "combined"-fault windows from the TRAIN missions.
  Refitting seed 0 on clean windows alone reproduces the frozen model exactly (largest
  probability difference 0.0), so differences come from the data mix and the threshold.
- **Faults** (`ml/src/sortie_ml/defensive/faults.py`): applied to raw sensor readings, random,
  deterministic in (seed, mission, flight), never searched against a model.
  `missing` = short GNSS dropouts and held values on other sensors; `noise` = extra zero-mean
  noise; `shift` = constant calibration offsets and baro drift; `combined` = all three;
  `severe` = all three at twice the size, never used in training.
- **Thresholds:** "same" uses the frozen threshold (0.98) for both. "Recalibrated" picks each
  model's threshold on VALIDATION missions, clean and faulted pooled, for at most 1 false alarm
  per flight-hour (retrained: 0.96, seed 3: 0.98; frozen: 0.98-0.99).
- **Held out:** 1,800 new in-distribution flights (simulator seed 20270101) and 900 new OOD
  flights (seed 20270102), generated after models and thresholds were written. The same flights
  are reused across fault profiles, so profiles are paired. They use the simulator's existing
  scenarios, including its labelled jamming and spoofing flights.
- **Alarms:** three consecutive attack calls. Numbers are means over five seeds.

## Held-out simulation

Macro F1 is per window. FA/h is false alarms per normal flight-hour (42.3 h in-distribution,
13.3 h OOD). "Det J / S" is the share of jammed / spoofed flights that raised the right alarm.

| Set | Model | Threshold | Macro F1 | FA/h | Det J | Det S |
|---|---|---|---|---|---|---|
| clean | frozen | same | 0.587 | 1.16 | 0.59 | 0.51 |
| clean | retrained | same | 0.529 | 0.75 | 0.54 | 0.48 |
| clean | retrained | recalibrated | 0.578 | 2.05 | 0.58 | 0.57 |
| combined | frozen | same | 0.482 | 0.98 | 0.58 | 0.22 |
| combined | retrained | same | 0.452 | 0.15 | 0.52 | 0.27 |
| combined | retrained | recalibrated | 0.487 | 0.46 | 0.56 | 0.35 |
| severe | frozen | same | 0.417 | 2.93 | 0.56 | 0.18 |
| severe | retrained | same | 0.413 | 0.10 | 0.46 | 0.195 |
| severe | retrained | recalibrated | 0.436 | 0.34 | 0.50 | 0.23 |
| OOD clean | frozen | same | 0.535 | 1.02 | 0.55 | 0.075 |
| OOD clean | retrained | same | 0.388 | 0.78 | 0.29 | 0.04 |
| OOD clean | retrained | recalibrated | 0.415 | 2.83 | 0.32 | 0.11 |
| OOD combined | frozen | same | 0.510 | 1.66 | 0.56 | 0.02 |
| OOD combined | retrained | same | 0.366 | 0.17 | 0.26 | 0.02 |

Per class (precision / recall / F1):

| Set | Model, threshold | normal | jammed | spoofed |
|---|---|---|---|---|
| clean | frozen, same | .80/1.00/.89 | .98/.33/.50 | .97/.23/.37 |
| clean | retrained, same | .79/1.00/.88 | .97/.23/.37 | .98/.20/.33 |
| clean | retrained, recal. | .81/1.00/.89 | .95/.27/.42 | .95/.27/.42 |
| combined | frozen, same | .78/.99/.87 | .73/.32/.45 | .99/.07/.13 |
| combined | retrained, same | .77/1.00/.87 | .98/.20/.33 | .99/.08/.15 |
| combined | retrained, recal. | .78/1.00/.88 | .96/.24/.38 | .97/.11/.20 |
| OOD clean | frozen, same | .86/1.00/.92 | .99/.46/.62 | .52/.03/.06 |
| OOD clean | retrained, same | .82/1.00/.90 | .99/.13/.23 | .43/.02/.03 |

All nine sets, bootstrap 95 % intervals, paired false-alarm differences and confusion matrices
are in `ml/results/defensive/summary.json`.

## Real PX4 logs (REUSED, not fresh, assumed normal)

All three log sets were already looked at in earlier rounds, and none has attack labels, so
this measures only how often each detector alarms. 33 of 52 logs had a usable cruise segment.

| Log set | Hours | frozen, same | retrained, same | frozen, recal. | retrained, recal. |
|---|---|---|---|---|---|
| dev (5 logs) | 0.45 | 33.2 | 32.8 | 26.5 | 39.0 |
| test (13 logs) | 1.75 | 11.9 | 11.3 | 9.2 | 17.4 |
| test2 (15 logs) | 2.02 | 2.3 | 2.1 | 1.6 | 4.4 |
| **all reused (33)** | 4.21 | **9.5** | **9.2** | **7.4** | **13.4** |

Paired retrained-minus-frozen change on all logs: same threshold -0.38/h (95 % CI -1.45 to
+0.71, no measurable difference); recalibrated +6.08/h (+3.09 to +9.66, worse). No column
meets the 1 false alarm per hour budget on the pooled logs.

## Limits

- Simulation only for attack metrics. Real logs give false alarms only.
- The fault sizes are engineering guesses, not measured from hardware.
- `severe` can take up to 6 satellites from a 7-12 satellite GPS-only receiver, which may leave
  too few for a valid fix. Read that row as a stress test, not realistic wear.
- The drop in jam detection may be because, without C/N0, jamming looks much like the benign
  dropouts added to training. This was not tested by ablation.
- Only `gbm_px4` was retrained (logistic regression is in the pickle for format compatibility).
- The held-out results have now been seen. Any further tuning needs new held-out seeds.

## Reproduce

Raw data and pickled artifacts are not distributed. On a machine with `in_v2`, `results_v2` and the `px4/` log folders under `~/sortie-ml-data`:

```
cd ml && uv sync && sh run_defensive.sh      # about 70 minutes, at most 3 CPU threads
```

Models are pickles: load only ones you built yourself.

```python
from pathlib import Path
from sortie_ml.response.detector import load_gbm_px4
spec = load_gbm_px4(Path.home() / "sortie-ml-data/defensive_today/results/seed_4")   # seed picked on validation
```
