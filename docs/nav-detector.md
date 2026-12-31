# Nav detector, milestone 1: GNSS jamming and spoofing detection

<sub>[README](../README.md) · previous: [day-09](day-09.md)</sub>

Goal: classify a 10 s window of a drone's sensor data as `normal`, `jammed` or `spoofed`, and
be honest about how far that result carries. Sortie's frames have ground truth, but its GPS-loss
model (day 5) is a heading random walk; a detector trained on that alone would only learn to
invert that formula. So this milestone adds a **sensor layer** (IMU, magnetometer, barometer,
airspeed, and a GNSS receiver with C/N0, satellites and HDOP), simulated jamming and spoofing
on top of it, labelled data at Monte Carlo scale, a classic baseline, a small neural network,
an out-of-distribution (OOD) test, and a false-alarm check on real PX4 flight logs.

> **Legal note.** Simulation only. Nothing here transmits, and nothing describes how to build
> or operate a jammer or spoofer; the models describe what interference does to a receiver,
> using textbook link-budget formulas. Operating GNSS jammers or spoofers is illegal in the US
> (47 U.S.C. §§ 302a(b), 333; FCC enforcement) and in most other countries.

## How to run

```bash
# Data (seeded, deterministic for a given numpy version; --workers only changes speed)
cd ml
uv run python -m sortie.sensors.dataset --runs 6000 --out DATA/in  --seed 1 --workers 4
uv run python -m sortie.sensors.dataset --runs 2000 --out DATA/ood --seed 2 --workers 4 --preset ood
# Train all six detectors, score in-distribution test + OOD (writes metrics.json and models)
uv run python -m sortie_ml.experiment --data DATA/in --ood DATA/ood --out RESULTS
# Real PX4 logs: pick and download <= 5 public fixed-wing logs, then count false alarms
curl -L https://review.px4.io/dbinfo -o dbinfo.json
uv run python -m sortie_ml.px4.fetch --index dbinfo.json --out LOGS --max 5
uv run python -m sortie_ml.px4.real_eval --logs LOGS --models RESULTS --sim DATA/in --out real.json
uv run python -m sortie_ml.plots --metrics RESULTS/metrics.json --out PLOTS
```

`ml/` is its own uv project (PyTorch 2.2.2 CPU, scikit-learn, pyulog) that depends on `sim/`.
PyTorch is pinned to 2.2.2 because that is the last release with Intel-macOS wheels, and the
training machine is a 2013 Mac Pro (Xeon E5-1650 v2, AVX but no AVX2/FMA). Torch runs there
on its generic CPU kernels (`get_cpu_capability() == "NO AVX"`), limited to 4 threads.

## Sensor models (`sim/src/sortie/sensors/`)

The true trajectory comes from Sortie's own `simulate()` run at 0.1 s steps (turn-rate limit,
climb rate, wind drift); velocity and acceleration are finite differences of it. Every model
is pure and seeded (numpy `Generator`), and every array is read-only.

| Sensor | Model | Assumption / source |
|---|---|---|
| IMU (accel + gyro) | white noise + turn-on bias + bias random walk + vibration, reported at 10 Hz in the level NED frame | ICM-20602 / MPU-6000-class datasheet densities: 200 µg/√Hz (0.002 m/s²/√Hz), 0.005 °/s/√Hz; 1 kHz averaged to 10 Hz gives σ = N·√10 Hz. Post-calibration bias 0.05 m/s², 0.1 °/s. Vibration 0.3 m/s², 0.2 °/s (assumption). Bias lives in the body frame and turns with heading. |
| Magnetometer heading | noise + constant hard-iron residual | 1.5° noise, up to ±5° residual after calibration (assumption) |
| Barometer | noise + linear drift | 0.3 m noise (MS5611-class), up to 5 mm/s drift (weather) |
| Airspeed | noise + scale error + gusts | 0.3 m/s, ±3 % calibration, gusts as Gauss-Markov noise σ 0.2–0.8 m/s, τ 3 s, on the measured airspeed only |
| GNSS receiver | 8–14 GPS satellites, each with its own C/N0 (≈44 dB-Hz ± 3, 1 dB slow wander, 0.5 dB epoch noise); tracked above 27 dB-Hz; fix needs 4 | Position error = correlated (1.2 m, τ 60 s) + 0.15 m white, × HDOP/HDOP₀; velocity 0.05 m/s. Errors scale with √(10^(ΔC/N0/10)) (tracking jitter ∝ 1/√(C/N0)); HDOP = HDOP₀·√((n_view−3)/(n_tracked−3)). Airframe masking drops 1–3 satellites for 2–8 s about every 2 min, so a satellite dip alone is not proof of jamming. |

**Jamming.** A ground jammer with EIRP `P` sits beside the route and switches on partway
through the flight. J/S = P − FSPL(r) + G_rx − S with FSPL(r) = 20·log10(4πr/λ_L1),
S = −158.5 dBW (IS-GPS-200 minimum L1 C/A power) and G_rx = −10 dB (a patch antenna sees a
ground jammer near the horizon). Each satellite's C/N0 then follows Kaplan & Hegarty's
effective-C/N0 formula, 1/(C/N0)_eff = 1/(C/N0) + (J/S)/(Q·Rc). As the drone closes in, C/N0
falls smoothly (power goes as 1/r²), satellites drop below the tracking threshold, noise and
HDOP grow, and finally the fix is lost.

**Spoofing (drag-off).** From the capture time the receiver reports a counterfeit world: the
position slides away from the truth at a speed that ramps up to 1–5 m/s over 5–30 s, with
matching counterfeit velocity, so the GNSS stays self-consistent. Because one transmitter
sends every signal, C/N0 is strong (45–52 dB-Hz) and unusually uniform (0.3–1.5 dB spread),
the satellite count is whatever the spoofer simulates (8–12), and HDOP is clean. What it
can't fake is agreement with the air data and the IMU.

**Channels (22 at 10 Hz, `channels.py`).** Raw-ish: fix flag, satellite count, C/N0 mean and
spread, HDOP, GNSS velocity, per-sample GNSS position and altitude change, level-frame
acceleration and yaw rate, magnetic heading (sin, cos), barometric altitude change, airspeed,
plus one navigation-filter output: a slow (τ = 60 s) wind estimate of GNSS velocity − air
velocity, and its innovation `vel_resid`. That is how a flight controller notices GNSS and air
data disagreeing. The **same function** builds channels from real PX4 logs.

**Labels.** Per sample: `spoofed` while the spoofer holds the receiver; `jammed` while
interference costs ≥ 3 dB of C/N0 (weaker jamming isn't detectable, so it's labelled normal);
otherwise `normal`. A window takes the label of its last sample. Training and window scoring
skip transition windows (an attack label with under 20 % of the window under attack, or a
normal label with any attack sample in it); streaming metrics use every window.

**Open loop.** Attacks change what the sensors *report*, not where the drone flies. A real
spoofed autopilot would be steered off course, which would add its own signature.

## Data

| Set | Flights | Missions | Flight-hours | Windows (normal / jammed / spoofed) | Generation time |
|---|---|---|---|---|---|
| In-distribution (`--preset in`, seed 1) | 6,000 | 2,000 | 511.8 | 662,389 / 59,803 / 172,232 | 188 s (4 processes) |
| OOD (`--preset ood`, seed 2) | 2,000 | 667 | 118.6 | 139,427 / 23,208 / 41,978 | 45 s |

Each mission is a random 3–6-leg route flown 3 times with a new speed (12–22 m/s), wind
(0–10 m/s), sensors and attack (40 % normal, 30 % jammer, 30 % spoofer; attack onset 15–60 %
into the flight). Windows are 10 s long every 2 s. **The split is by mission** (70/15/15 →
4,200 / 900 / 900 flights), so a route never appears in both train and test.

The OOD set is a separate world that shifts every knob: speed 18–26 m/s, IMU errors 2–3×,
gusts 0.8–1.5 m/s, a weaker sky (38–44 dB-Hz), narrowband jammers (Q = 1) with −40 to 0 dBW
from 1.5–4 km, and a careful spoofer (0.3–1.2 m/s drift over 30–90 s, C/N0 40–46 dB-Hz with
a natural 2–3.5 dB spread, real-fix-like noise).

## Models (`ml/src/sortie_ml/`)

- **Baseline**: hand features a navigation engineer would write (`sensors/features.py`, 20
  features): C/N0 level, minimum, trend and spread; satellite count, drop and fix fraction;
  HDOP; the GNSS-vs-air-data residual (mean, max, end) and wind-estimate change; GNSS velocity
  change vs integrated IMU acceleration over 1 s; GNSS position change vs GNSS velocity; GNSS
  vs baro altitude change. Fitted with **gradient boosting** (`HistGradientBoostingClassifier`)
  and **logistic regression**, balanced class weights.
- **Small NN**: a **1D-CNN** over the raw window: 3 conv layers (32/48/64 channels, kernel 5
  = 0.5 s, BatchNorm, ReLU, stride 2 on the last two), average + max pooling, one linear layer.
  **27,379 parameters** (27,059 without C/N0). Normalization (train mean/std) is stored inside
  the model. AdamW, class-weighted cross-entropy, batch 512, best epoch by validation
  macro-F1 (patience 3).
- Each is trained twice: **`full`** (all 22 channels) and **`px4`** (no C/N0 channels, because
  stock PX4 logs don't record per-satellite C/N0). Training used 250,000 windows sampled from
  the train missions. The CNN took 513 s (`full`, 8 epochs) and 237 s (`px4`, 6 epochs) on 4
  Xeon threads, the baselines 10–18 s, and the whole experiment with scoring 17 min.

## Metrics

- **Per-window**: precision, recall and F1 per class, macro-F1, confusion matrix.
- **Streaming**: run the detector every 1 s on the last 10 s. An **alarm** needs the same
  attack class on 3 consecutive calls (persistence 3; persistence-1 numbers are in
  `ml/results/v1/metrics.json`). **Detection latency** = seconds from the attack onset (first
  labelled attack sample) to the first correct-class alarm. **Detected** = share of attacked
  flights that get one. **False alarms per flight-hour** = alarm onsets on attack-free flights
  ÷ their hours (28.4 h in the in-distribution test set, 46.7 h in OOD).

## Results

### In-distribution test (900 held-out flights from 300 unseen missions)

| Model | Macro-F1 | F1 normal | F1 jammed | F1 spoofed | False alarms / flight-h | Jam detected | Jam latency median / p90 (s) | Spoof detected | Spoof latency median / p90 (s) |
|---|---|---|---|---|---|---|---|---|---|
| `gbm_full` | **0.990** | 0.997 | 0.973 | 0.999 | **0.14** | 98% | 2.7 / 5.8 | 100% | 3.2 / 5.7 |
| `logreg_full` | 0.975 | 0.992 | 0.940 | 0.993 | 2.43 | 99% | 2.6 / 4.6 | 100% | 3.4 / 6.2 |
| `cnn_full` | 0.987 | 0.997 | 0.966 | 1.000 | 0.28 | 97% | 3.5 / 8.5 | 100% | 3.4 / 3.9 |
| `gbm_px4` | 0.966 | 0.990 | 0.913 | 0.995 | 3.66 | 98% | 3.1 / 9.5 | 100% | 4.1 / 8.5 |
| `logreg_px4` | 0.931 | 0.973 | 0.865 | 0.955 | 16.06 | 97% | 3.2 / 10.9 | 100% | 6.6 / 12.3 |
| `cnn_px4` | 0.981 | 0.995 | 0.952 | 0.998 | 0.35 | 98% | 4.9 / 15.4 | 100% | 4.1 / 5.5 |

139 jammed flights (jammers whose effect never reached 3 dB are not counted) and 289 spoofed.
About 2 s of each latency is the persistence rule itself (3 calls 1 s apart).

### Out of distribution (2,000 flights from the shifted world, never seen in training)

| Model | Macro-F1 | F1 normal | F1 jammed | F1 spoofed | False alarms / flight-h | Jam detected | Jam latency median / p90 (s) | Spoof detected | Spoof latency median / p90 (s) |
|---|---|---|---|---|---|---|---|---|---|
| `gbm_full` | 0.637 | 0.872 | 0.878 | 0.161 | 2.92 | 100% | 2.5 / 3.0 | 44% | 4.9 / 8.2 |
| `logreg_full` | 0.566 | 0.845 | 0.790 | 0.065 | 14.60 | 100% | 2.5 / 3.1 | 38% | 3.9 / 6.9 |
| `cnn_full` | 0.608 | 0.866 | 0.950 | 0.009 | 0.90 | 100% | 3.2 / 4.7 | 2% | 17.8 / 82.1 |
| `gbm_px4` | **0.820** | 0.914 | 0.895 | **0.651** | 12.73 | 100% | 2.7 / 6.5 | **83%** | 3.8 / 12.5 |
| `logreg_px4` | 0.566 | 0.772 | 0.681 | 0.246 | 102.87 | 100% | 2.7 / 5.0 | 81% | 14.5 / 68.3 |
| `cnn_px4` | 0.609 | 0.868 | 0.947 | 0.011 | 0.90 | 100% | 3.7 / 7.9 | 5% | 48.9 / 142.5 |

379 jammed and 638 spoofed flights.

![CNN confusion matrices](images/nav-detector/confusion_cnn_full.png)
![GBM confusion matrices](images/nav-detector/confusion_gbm_full.png)
![Median detection latency](images/nav-detector/latency.png)

### Real PX4 flights (false alarms only)

Five public fixed-wing logs from PX4 Flight Review (real hardware, PX4 v1.14–v1.16, auto
missions, 2 flying wings and 3 standard planes; IDs in `ml/results/v1/px4_logs.json`). After
keeping only cruise (airspeed ≥ 10 m/s for ≥ 60 s) that is **5 segments, 0.45 flight-hours**.
All are assumed normal. Only the `px4` models apply (no C/N0 in the logs).

| Model | Alarms | False alarms / flight-h | With satellites/HDOP clamped to the sim range (diagnostic) |
|---|---|---|---|
| `gbm_px4` | 45 | 101 | 12 alarms, 27 / h |
| `logreg_px4` | 57 | 128 | 49 alarms, 110 / h |
| `cnn_px4` | 14 | 31 | 11 alarms, 25 / h |

In simulation the same models raise 0.35–16 false alarms per hour. On real flights it's
**31–128 per hour**: unusable as-is. Most alarms are "spoofed" calls. The channel statistics
(`real_px4.json`) show why:

| Channel | Sim (in-distribution) | Real logs |
|---|---|---|
| Satellites used | 10.6 ± 2.0 | 27–45 (multi-constellation receivers) |
| HDOP | ~0.7–1.3 | median 0.40–0.55, with occasional invalid spikes (up to ~100) logged while the fix is still 3D |
| GNSS-vs-air-data residual (`vel_resid`, per axis) | mean ≈ 0, std 0.75 m/s | mean up to 2.5 m/s, std 1.3–7.9 m/s |

Clamping the satellite count and HDOP into the simulated range (a diagnostic, not a fix)
removes roughly 70 % of the boosted trees' alarms, so the satellite mismatch is one cause.
Tens of alarms per hour remain, which points at the air-data residual: real wind changes,
sideslip, airspeed calibration and the EKF-fused yaw (used as "heading") make real GNSS and
air data disagree far more than the sim's do. (With persistence 3 an alarm whose class flips
between jammed and spoofed can restart and count twice, which is why one clamped CNN number
went up.)

## What the results say

1. **In distribution, everything looks excellent**: macro-F1 0.93–0.99, 97–100 % of attacked
   flights caught, median latency 3–7 s, under 1 false alarm per hour for the best models. That mostly shows
   the simulated in-distribution attacks are easy: a loud spoofer changes the C/N0 level, the
   satellite count and the HDOP all at once. **The classic baseline matches or beats the CNN**
   (gradient boosting 0.990 macro-F1 vs 0.987).
2. **Jamming detection generalizes; spoofing detection mostly doesn't.** OOD, every model
   still finds 100 % of the jammers (C/N0 and satellite loss are physics the shift doesn't
   hide). Against the careful spoofer, the models that had C/N0 learned "uniform strong C/N0
   means spoofing" and miss it (CNN 2 %, boosted trees 44 % of flights). The best OOD
   spoofing detector was gradient boosting **without** C/N0 (83 % detected, F1 0.65): with no
   C/N0 shortcut available, it had to rely on air-data consistency, and that check is what a
   spoofer can't fake. My hypothesis (not tested here) is that the CNN instead latched onto
   the satellite-count and HDOP jump at capture.
3. **Sim-to-real is the real gap.** On real normal flights the false-alarm rate is 8–90× the simulated one (31–128 per hour).
   The sensor layer is good enough to compare methods, not to field a detector.

## Limitations

- **Sim-to-real gap.** Constant wind with scalar gusts on airspeed only (no sideslip, no
  wind shear, no gust effect on the ground track); GPS-only receiver (8–14 satellites) where
  real ones track 4 constellations; no multipath, no ionosphere, no receiver clock; no
  take-off, landing or loiter phases.
- **No labelled real jamming or spoofing.** The real-log test measures false alarms only, on
  0.45 flight-hours from 5 flights: a small sample with wide uncertainty. Nothing here
  supports a claim about real-world detection accuracy.
- **Simplified RF.** Free-space path loss, one fixed antenna gain toward the jammer, a single
  wideband or tone interferer, no terrain masking, no AGC (automatic gain control) signature,
  and no jam-then-spoof sequence. The spoofer is a smooth drag-off with consistent
  velocity; it doesn't fake the clock or vertical drift.
- **Open loop.** Attacks don't steer the simulated drone.
- **PX4 mapping is lossy.** No C/N0; heading is the EKF yaw (which already fuses GNSS), not a
  raw magnetometer; 5 Hz GPS interpolated to 10 Hz.
- One seed per configuration; no confidence intervals on the ML metrics yet.

## Next steps

1. **Close the sim-to-real gap before anything else**: domain randomization (multi-
   constellation satellite counts, HDOP 0.4–1.3, sideslip and wind-shear models, airspeed
   calibration error, EKF-like heading), validated on a *fresh* set of real logs, because these 5
   logs have now informed the diagnosis.
2. **Outage navigator**: when the detector fires, keep navigating with an EKF (IMU + air data +
   baro + magnetometer) plus a small learned correction for its drift, scored against Sortie's
   truth.
3. **Real interference data**: the public Jammertest (Norway) recordings to test jamming and
   spoofing detection on real receivers, and PX4 SITL with its GPS failure injection for a
   closed-loop autopilot.

## Artifacts

In the repo: `ml/results/v1/` (`metrics.json`, `real_px4.json`, `real_px4_clamped.json`, the
two CNN weight files `cnn_full.pt` / `cnn_px4.pt`, 118 KB each, and `px4_logs.json`) and the
plots in `docs/images/nav-detector/`. On the training machine (not in git): datasets in
`~/sortie-ml-data/in_v1` (1.3 GB) and `~/sortie-ml-data/ood_v1` (306 MB), the fitted
scikit-learn baselines `~/sortie-ml-data/results_v1/baselines_{full,px4}.pkl` (pickles are
kept out of a public repo), and the logs in `~/sortie-ml-data/px4/logs/`.

PX4 logs: © PX4 contributors, from [logs.px4.io](https://logs.px4.io), licensed CC-BY
([PX4 docs](https://docs.px4.io/main/en/dev_log/flight_log_analysis_statistical)); downloaded
with PX4's own rate-limit etiquette (one request every 6 s).
