# Nav detector: GNSS jamming and spoofing detection

<sub>[README](../README.md) · previous: [day-09](day-09.md)</sub>

> **Two parts.** Milestone 1 (first, below) built the sensor layer and the detectors and found
> they raise 31–128 false alarms per hour on real flights. [Round 2](#round-2) rebuilt the
> sensor layer against real-flight statistics and re-measured everything with five seeds,
> confidence intervals and a fresh set of real flights. The milestone-1 text is left as it was
> written; its commands and numbers belong to commit `2ad5345`, and the code on this branch is
> round 2 (a different channel layout and command line).

## Milestone 1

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

### How to run (milestone 1, commit `2ad5345`)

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

### Sensor models (`sim/src/sortie/sensors/`)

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

### Data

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

### Models (`ml/src/sortie_ml/`)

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

### Metrics

- **Per-window**: precision, recall and F1 per class, macro-F1, confusion matrix.
- **Streaming**: run the detector every 1 s on the last 10 s. An **alarm** needs the same
  attack class on 3 consecutive calls (persistence 3; persistence-1 numbers are in
  `ml/results/v1/metrics.json`). **Detection latency** = seconds from the attack onset (first
  labelled attack sample) to the first correct-class alarm. **Detected** = share of attacked
  flights that get one. **False alarms per flight-hour** = alarm onsets on attack-free flights
  ÷ their hours (28.4 h in the in-distribution test set, 46.7 h in OOD).

### Results

#### In-distribution test (900 held-out flights from 300 unseen missions)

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

#### Out of distribution (2,000 flights from the shifted world, never seen in training)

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

#### Real PX4 flights (false alarms only)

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

### What the results say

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

### Limitations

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

### Next steps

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

### Milestone-1 artifacts

In the repo: `ml/results/v1/` (`metrics.json`, `real_px4.json`, `real_px4_clamped.json`, the
two CNN weight files `cnn_full.pt` / `cnn_px4.pt`, 118 KB each, and `px4_logs.json`) and the
plots in `docs/images/nav-detector/`. On the training machine (not in git): datasets in
`~/sortie-ml-data/in_v1` (1.3 GB) and `~/sortie-ml-data/ood_v1` (306 MB), the fitted
scikit-learn baselines `~/sortie-ml-data/results_v1/baselines_{full,px4}.pkl` (pickles are
kept out of a public repo), and the logs in `~/sortie-ml-data/px4/logs/`.

PX4 logs: © PX4 contributors, from [logs.px4.io](https://logs.px4.io), licensed CC-BY
([PX4 docs](https://docs.px4.io/main/en/dev_log/flight_log_analysis_statistical)); downloaded
with PX4's own rate-limit etiquette (one request every 6 s).

## Round 2

Milestone 1 ended with three measured problems: 31–128 false alarms per hour on real flights,
models that had learned "strong uniform C/N0 = spoofing" instead of physics, and one seed
with no uncertainty. Round 2 rebuilds the sensor layer against statistics from real logs,
removes the shortcuts, fixes the decision rule, and measures everything with five seeds,
confidence intervals and real flights the models never influenced.

**The short version.** On 15 fresh real flights (2.0 flight-hours, aircraft not seen before),
the gradient-boosting detector without C/N0 went from **55 to 2.3 false alarms per hour**
(95 % CI 0–6.0) and logistic regression from 126 to 7.0. The small CNN did **not** improve
(38 → 34 per hour). The price is honesty about detection: in a simulated world whose noise
matches real flights, the detectors that work on real logs catch about **58 % of jammers and
19–50 % of spoofers** at one false alarm per hour, and almost none of the slow, careful
spoofers in the shifted world (5–7 %). Milestone 1's 97–100 % came from a world that was too
clean. Details, including what did not work, follow.

> **Legal note (unchanged).** Simulation only. Nothing here transmits, and nothing describes
> how to build or operate a jammer or spoofer; the models describe what interference does to a
> receiver's outputs. Operating GNSS jammers or spoofers is illegal in the US (47 U.S.C.
> §§ 302a(b), 333) and in most other countries.

### How to run (round 2)

```bash
cd ml
# Data (seeded and deterministic; --workers only changes speed)
uv run python -m sortie.sensors.dataset --runs 6000 --out DATA/in_v2  --seed 1 --workers 4
uv run python -m sortie.sensors.dataset --runs 2000 --out DATA/ood_v2 --seed 2 --workers 4 --preset ood
# Five seeds of all six detectors; thresholds calibrated on validation flights; writes
# RESULTS/seed_<s>/ and RESULTS/summary.json (mean ± std over seeds, bootstrap CIs over flights)
uv run python -m sortie_ml.experiment --data DATA/in_v2 --ood DATA/ood_v2 --out RESULTS \
    --epochs 6 --max-train 150000 --seeds 0 1 2 3 4
# Real logs: a fresh set that shares no log and no aircraft with the listed earlier logs
curl -L https://review.px4.io/dbinfo -o dbinfo.json
uv run python -m sortie_ml.px4.fetch --index dbinfo.json --out LOGS_NEW --max 25 \
    --exclude-logs OLD/logs.json --max-per-vehicle 2
uv run python -m sortie_ml.px4.real_eval --logs LOGS_NEW --models RESULTS --out real.json
uv run python -m sortie_ml.px4.realism  --logs LOGS_DEV --sim v2=DATA/in_v2 --out realism.json
uv run python -m sortie_ml.plots_v2 --v1 results/v1 --v2 results/v2 --out ../docs/images/nav-detector
```

### What changed in the sensor layer, and why

| Change | Why (what milestone 1 or the real logs showed) | Where |
|---|---|---|
| **Four constellations.** GPS, GLONASS, Galileo and BeiDou satellites, each constellation with its own signal power, chip rate and C/N0 level. Receiver class is drawn per flight: GPS-only (7–12 satellites, 25 %), GPS+GLONASS (11–21, 20 %), four-constellation (18–45, 55 %). | Real receivers reported 27–45 satellites; the sim had 8–14. | `constellations.py`, `gnss.py` |
| **HDOP follows the satellite count:** HDOP = geometry × 2.7 / √(n − 3), optionally reported in 0.1 steps. | Fitted to the development logs (27 satellites → 0.55, 31 → 0.51, 45 → 0.42). | `constellations.py` |
| **The count moves on a normal flight:** masking events scaled to the sky, a few satellites that flicker all flight, and satellites acquired only after take-off. | Real counts change 3–50 times a minute and drift upward; the sim's barely moved, so any movement looked like an attack. | `gnss.py` |
| **Receiver hiccups:** on 40 % of flights, short dropouts with HDOP 99.99/9999, 0–5 satellites and a position at latitude 0, sometimes with the fix flag still 3D. | Seen in 4 of the 5 development logs. | `gnss_glitch.py` |
| **Latency and smoothing:** position arrives 0–0.2 s late, velocity up to 0.25 s later still; the correlated position error is smoothed; 5 Hz receivers are interpolated. | Real position is smooth to 3 cm between samples (sim: 27 cm), yet disagrees with velocity by 0.2–0.9 m per second in turns. | `gnss.py`, `noise.py` |
| **Jamming hits every L1-band constellation**, each with its own J/S and spreading gain. | A multi-constellation receiver does not keep a fix just because only GPS was modelled. | `attacks.py`, `gnss.py` |
| **Two spoofing scopes:** all constellations counterfeit, or GPS only with the others authentic. In the second the fix is a blend pulled by the spoofed share of satellites, and the position jumps whenever the satellite mix changes (cross-constellation inconsistency). | The harder, more realistic cases milestone 1 lacked. | `gnss_spoof.py` |
| **Spoofer signal strength is relative to the real sky:** 35 % "crude" (3–8 dB strong, uniform), 65 % "careful" (within ±2 dB, natural spread and fading). The spoofer reproduces the satellites in view, minus 0–3. | Milestone-1 models keyed on strong uniform C/N0 and on the jump in satellite count and HDOP at capture. | `scenario.py`, `sampling.py` |
| **Time-varying wind:** slow drift (σ 0.3–2.2 m/s over minutes), gust fronts (steps of 1–5 m/s), and turbulence (first-order Dryden-like, σ 0.4–2.2 m/s, correlation length 150–500 m). | Real GNSS-vs-air-data disagreement was 2–10× the simulated one. | `wind_field.py` |
| **Air-data errors:** pitot scale error (up to 4–18 %), offset, sideslip (trim, turn skid, gusts), angle of attack growing with load factor, heading bias (2–12°) and a wandering heading error (1–9°). | Same. The "heading" in a PX4 log is an EKF estimate, not a clean compass. | `air_data.py` |
| **IMU attitude error** leaks gravity into the horizontal axes (0.17 m/s² per degree). | Real IMU-vs-GNSS velocity disagreement has a heavier tail. | `imu.py` |
| **Validity masking:** a GNSS sample counts only with a fix, ≥ 4 satellites, HDOP ≤ 10, no impossible position step, and a 0.2 s guard band; a `gnss_valid` channel says so and garbage never reaches a model. | HDOP spikes to 9999 with the fix still 3D. | `channels.py` |
| **Ratios instead of absolute counts:** satellites and HDOP relative to the flight's own slow baseline, C/N0 relative to its baseline; the absolute count and HDOP are kept for statistics but are not model inputs. | A detector must not learn the receiver class. | `channels.py`, `features.py` |

Simplifications worth knowing: the jammer is one interferer with the same received power in
every L1-band signal and the GPS L1 path loss (no spectral shape, GLONASS's frequency offset
ignored); receivers are single-band; a GPS-only spoof pulls an equal-weight least-squares fix
with no RAIM or fault exclusion; wind changes alter the air-relative velocity but not the
true ground track (Sortie's autopilot holds the route); attacks are still open loop.

### Two changes to how the detector is trained and judged

**Spoofing is labelled by an alert limit.** Milestone 1 labelled a flight "spoofed" from the
instant of capture. With GPS-only spoofs against a 40-satellite receiver that creates
positives nobody can see (a pull of 0.1 m/s), and a model trained to find them raises false
alarms instead. Now a sample is `spoofed` once the counterfeit signals have pulled the
reported position **10 m** from where an honest receiver would put it, the same idea as a
horizontal alert limit in GNSS integrity monitoring, and the twin of the 3 dB rule for
jamming. Between capture and the limit the sample is *undetermined*: excluded from training
and window scoring. Detection latency is counted from the limit. The attack has then been
running for a median of 15 s in-distribution and 52 s in the shifted world, so "latency 1 s"
below means one second after the position error passed 10 m, not after the attack began.
In the shifted world 195 of 610 spoofers never pull 10 m before the flight ends and are not
counted as attacks.

**The alarm threshold is set by a false-alarm budget.** Milestone 1 alarmed on the most likely
class. Round 2 picks, per model and seed, the lowest probability threshold that gives at most
**1 false alarm per flight-hour on the simulated validation flights** (never test flights,
never real logs), and reports detection at that operating point. The thresholds came out at
0.94–0.98. The "most likely class" rule is still reported, as `@argmax`, because it is the
like-for-like comparison with milestone 1, and because it is sobering: in the realistic world
it raises 14–171 false alarms per hour in simulation.

Other details are as in milestone 1: 10 s windows, an alarm needs 3 consecutive attack calls,
split by mission (4,200 / 900 / 900 flights), the same six models. The hand features were
rewritten on the ratio channels and two checks were added (a whole-window IMU-vs-GNSS
velocity check, and the GPS-vs-other-constellations C/N0 gap), for 24 features with C/N0 and
16 without.

### Sim-vs-real statistic matching

The same statistics (`sensors/realism.py`) on normal simulated flights and on real cruise
segments, over valid GNSS samples. Calibration used only the five development logs. Each cell
is the median across flights with the 10th–90th percentile in brackets.

| Statistic | Real, 5 development logs | Sim, milestone 1 | Sim, round 2 | Real, 15 fresh flights (not used for calibration) |
|---|---|---|---|---|
| Satellites used | 31 [29, 44] | 11 [8, 14] | 22 [8, 33] | 17 [10, 28] |
| HDOP | 0.49 [0.40, 0.55] | 0.98 [0.75, 1.24] | 0.65 [0.48, 1.30] | 0.56 [0.24, 0.84] |
| Satellite-count changes per minute | 8.9 [4.7, 48.6] | 0.9 [0.3, 1.8] | 10.5 [1.8, 35.5] | 3.0 [0.0, 22.3] |
| Invalid GNSS samples (%) | 0.98 [0, 1.36] | 0 | 0 [0, 2.6] | 0 [0, 0] |
| GNSS-vs-air residual, median (m/s) | 2.77 [2.25, 5.11] | 0.75 [0.56, 1.03] | 2.37 [1.68, 3.63] | 1.81 [1.18, 3.22] |
| GNSS-vs-air residual, 90th pct (m/s) | 4.93 [4.46, 8.50] | 1.43 [1.05, 1.94] | 4.57 [3.13, 6.65] | 3.92 [2.38, 6.71] |
| Wind-estimate change in 10 s, median (m/s) | 0.43 [0.30, 0.75] | 0.08 [0.04, 0.14] | 0.36 [0.23, 0.60] | 0.23 [0.12, 0.46] |
| Airspeed jitter about a 5 s mean (m/s) | 0.55 [0.36, 0.69] | 0.39 [0.33, 0.48] | 0.54 [0.36, 0.71] | 0.67 [0.22, 1.05] |
| Position step vs velocity × dt (m) | 0.03 [0.03, 0.07] | 0.27 [0.26, 0.27] | 0.04 [0.02, 0.07] | 0.06 [0.03, 0.08] |
| IMU vs GNSS velocity over 1 s (m/s) | 0.19 [0.16, 0.23] | 0.15 [0.13, 0.18] | 0.21 [0.13, 0.29] | **0.39 [0.23, 0.63]** |
| GNSS velocity step, std (m/s) | 0.23 [0.20, 0.29] | 0.13 [0.09, 0.18] | 0.15 [0.09, 0.24] | **0.28 [0.18, 0.38]** |
| Horizontal acceleration, std (m/s²) | 2.79 [2.12, 4.66] | 1.56 [0.94, 2.37] | 1.92 [1.13, 3.02] | **4.23 [2.74, 5.98]** |
| Yaw rate, std (°/s) | 9.2 [6.4, 11.9] | 5.0 [3.2, 7.1] | 6.1 [3.7, 8.2] | **12.7 [8.0, 18.9]** |
| Barometer step, std (m) | 0.29 [0.17, 0.41] | 0.44 [0.43, 0.45] | 0.33 [0.21, 0.48] | 0.37 [0.14, 0.61] |

![Sim vs real statistics](images/nav-detector/r2_sim_vs_real.png)

The noise statistics that were targeted now match: the GNSS-vs-air residual moved from 27 % of
the real median to 86 %, satellite-count activity from 11 % to 118 %, position smoothness from
9× too rough to 1.3×. Three things are **not** matched, and the fresh flights make it plainer
(bold): real aircraft manoeuvre about twice as hard as Sortie's waypoint-following drone (yaw
rate, acceleration, velocity steps), and with that comes a larger IMU-vs-GNSS disagreement.
That is a property of the flight profile (no loiters, no manual flying, 30°/s coordinated
turns between straight legs), not of one noise knob, and it was not fixed.

### Data (v2)

| Set | Flights | Flight-hours | Windows (normal / jammed / spoofed / undetermined) | Generation |
|---|---|---|---|---|
| In-distribution (`--preset in`, seed 1) | 6,000 | 358.5 | 455,102 / 46,518 / 101,699 / 15,172 | 283 s |
| OOD (`--preset ood`, seed 2) | 2,000 | 74.0 | 84,609 / 14,243 / 8,509 / 16,808 | 61 s |

The OOD world shifts every knob past the training range: 22–28 m/s aircraft, IMU errors 2–3×,
turbulence and slow wind 2.2–3.0 m/s, pitot scale error 18–24 %, heading wander 9–12°, a
37–41 dB-Hz sky, narrowband jammers (Q 1.0–1.2) of −35 to 0 dBW from 2.5–5 km, and spoofers
that are all "careful" in C/N0 and drift at 0.3–0.8 m/s after a 40–90 s ramp. Milestone 1's
sets are kept (`in_v1`, `ood_v1`); its numbers are not comparable cell by cell because the
two worlds and the two labelling rules differ.

### Results: simulation

Five seeds each. "±" is the standard deviation across seeds (retraining noise). Brackets are
bootstrap 95 % confidence intervals over test flights (2,000 resamples of flights, outcomes
averaged over seeds). False alarms are per flight-hour of attack-free flight.

**In-distribution test** (900 flights of 300 unseen missions: 382 normal flights = 21.5 h,
105 effective jammers, 269 spoofers that reach the alert limit):

| Model | Macro-F1 | F1 normal / jammed / spoofed | False alarms / flight-h | Jam detected | Jam latency median (s) | Spoof detected | Spoof latency median (s) | At argmax: FA/h, spoof detected |
|---|---|---|---|---|---|---|---|---|
| `gbm_full` | **0.899 ± 0.003** | 0.96 / 0.96 / 0.78 | 1.15 ± 0.34 [0.68, 1.71] | 99 % [97, 100] | 2.7 ± 0.0 | **86 % [82, 89]** | 1.0 ± 0.0 | 14.2, 97 % |
| `logreg_full` | 0.698 ± 0.002 | 0.90 / 0.94 / 0.25 | 0.62 ± 0.04 [0.30, 1.01] | 94 % [89, 98] | 3.6 ± 0.2 | 36 % [31, 42] | 30.0 ± 0.7 | 83.3, 93 % |
| `cnn_full` | 0.867 ± 0.020 | 0.95 / 0.95 / 0.71 | 1.15 ± 0.49 [0.57, 1.88] | 97 % [93, 99] | 3.9 ± 0.7 | 73 % [68, 77] | 0.8 ± 0.1 | 24.1, 96 % |
| `gbm_px4` | 0.612 ± 0.005 | 0.89 / 0.57 / 0.38 | 0.70 ± 0.06 [0.17, 1.46] | 58 % [49, 68] | 11.3 ± 0.5 | 50 % [45, 56] | 28.2 ± 3.7 | 68.1, 99 % |
| `logreg_px4` | 0.486 ± 0.005 | 0.88 / 0.46 / 0.12 | 1.17 ± 0.18 [0.70, 1.72] | 56 % [47, 66] | 15.5 ± 2.0 | 19 % [14, 23] | 59.7 ± 5.1 | 171.4, 99 % |
| `cnn_px4` | 0.567 ± 0.026 | 0.89 / 0.54 / 0.28 | 0.43 ± 0.28 [0.21, 0.68] | 58 % [50, 67] | 13.0 ± 1.8 | 34 % [29, 39] | 31.5 ± 6.2 | 68.8, 97 % |

**Out of distribution** (2,000 flights: 782 normal = 27.2 h, 363 effective jammers, 415
spoofers that reach the alert limit):

| Model | Macro-F1 | F1 normal / jammed / spoofed | False alarms / flight-h | Jam detected | Jam latency median (s) | Spoof detected | Spoof latency median (s) | At argmax: FA/h, spoof detected |
|---|---|---|---|---|---|---|---|---|
| `gbm_full` | **0.736 ± 0.010** | 0.95 / 0.97 / 0.28 | 1.74 ± 0.25 [1.10, 2.43] | 99 % [99, 100] | 2.8 ± 0.1 | **29 % [25, 33]** | 2.3 ± 0.6 | 17.0, 66 % |
| `logreg_full` | 0.636 ± 0.000 | 0.94 / 0.96 / 0.01 | 0.82 ± 0.03 [0.51, 1.16] | 98 % [97, 99] | 3.6 ± 0.2 | 1 % [0, 3] | 37.4 ± 4.0 | 107.1, 92 % |
| `cnn_full` | 0.702 ± 0.017 | 0.95 / 0.95 / 0.21 | 2.13 ± 1.40 [1.54, 2.76] | 99 % [98, 100] | 4.3 ± 0.6 | 21 % [18, 24] | 1.1 ± 0.4 | 36.2, 73 % |
| `gbm_px4` | 0.527 ± 0.001 | 0.91 / 0.63 / 0.04 | 1.25 ± 0.11 [0.74, 1.86] | 60 % [55, 64] | 11.2 ± 0.1 | 6 % [4, 8] | 18.6 ± 2.1 | 76.6, 84 % |
| `logreg_px4` | 0.506 ± 0.002 | 0.90 / 0.59 / 0.03 | 4.84 ± 1.10 [3.95, 5.79] | 58 % [53, 63] | 12.1 ± 0.0 | 7 % [4, 9] | 19.6 ± 0.8 | 177.4, 95 % |
| `cnn_px4` | 0.515 ± 0.011 | 0.91 / 0.60 / 0.04 | 0.81 ± 0.78 [0.57, 1.05] | 56 % [51, 60] | 11.9 ± 0.4 | 5 % [4, 7] | 41.1 ± 14.6 | 92.7, 82 % |

Spoof detection by what the spoofer counterfeits, in-distribution: `gbm_full` 90 % of GPS-only
spoofs and 81 % of all-constellation spoofs; `gbm_px4` **67 % vs 36 %**; `cnn_px4` 63 % vs
8 %. The GPS-only attack was meant to be the subtle one, and it is the easier one to catch:
the blended fix jumps whenever a satellite comes or goes, and position that disagrees with
velocity is visible without C/N0. An all-constellation spoof is self-consistent, and only air
data and the IMU can expose it.

**Milestone 1 next to round 2** (milestone-1 numbers from its own, easier test sets and at
its own decision rule, so read across a row with care):

| | Milestone 1 (1 seed, argmax) | Round 2 at argmax | Round 2 at the 1/h budget |
|---|---|---|---|
| In-distribution macro-F1, best model | 0.990 (`gbm_full`) | 0.919 | 0.899 ± 0.003 |
| In-distribution false alarms / h, `gbm_px4` / `cnn_px4` | 3.7 / 0.35 | 68 / 69 | 0.70 / 0.43 |
| In-distribution spoof detected, `gbm_px4` / `cnn_px4` | 100 % / 100 % | 99 % / 97 % | 50 % / 34 % |
| In-distribution jam detected, `gbm_px4` / `cnn_px4` | 98 % / 98 % | 87 % / 84 % | 58 % / 58 % |
| OOD spoof detected, `gbm_full` / `cnn_full` | 44 % / 2 % | 66 % / 73 % | 29 % / 21 % |
| OOD spoof detected, `gbm_px4` / `cnn_px4` | 83 % / 5 % | 84 % / 82 % | 6 % / 5 % |
| OOD false alarms / h, `gbm_px4` / `cnn_px4` | 12.7 / 0.9 | 77 / 93 | 1.25 / 0.81 |

![OOD spoofing detection](images/nav-detector/r2_ood_spoofing.png)

The figure compares each round at its own decision rule. Milestone 1's 83 % for `gbm_px4` came
with 12.7 false alarms per hour; held to one per hour, round 2 finds 6 %.

### Results: real flights (false alarms only)

Every real flight is assumed normal, so this measures false alarms and nothing else. Only the
models without C/N0 apply. Milestone-1 models were re-run with milestone-1 code on the same
logs (that path reproduces the published 45 / 57 / 14 alarms on the development logs exactly).

**How the real logs were used, in order.**
1. *Development logs* (the 5 from milestone 1, 0.45 h). Used to calibrate the sensor layer.
   After the first round-2 training the detectors raised 64 / 61 / 14 false alarms per hour
   there (`gbm` / `logreg` / `cnn`). Every remaining alarm was a "jammed" call, and the
   features behind them were position-vs-velocity disagreement and a rising satellite count,
   neither of which the simulated receiver produced. I added GNSS latency and late satellite
   acquisition, regenerated the data and retrained everything once. That is the only
   iteration made on real-flight results, and it used development logs only.
2. *First fresh set.* 22 public fixed-wing logs chosen by a rule fixed beforehand (same
   filter as milestone 1; no log and no aircraft shared with the development logs; at most 2
   per aircraft; newest first; ≤ 40 MB). 13 had a usable cruise segment (1.75 h). Evaluated
   once. It exposed a bug: one log reports HDOP = 0 for the whole flight (the driver never
   fills the field), which my validity rule read as "invalid GNSS". I fixed the rule (HDOP 0
   = not reported; simulated data is byte-for-byte unchanged by the fix, so no retraining).
   Having changed code after looking, this set is no longer a clean test.
3. *Final fresh set.* 25 more logs by the same rule, additionally excluding every aircraft of
   the first fresh set; 15 usable flights, 2.02 h. Downloaded before the fix, evaluated once
   after it, nothing changed since. **This is the headline.** IDs: `ml/results/v2/px4_logs_test.json`.

False alarms per flight-hour. Round 2: mean ± std over 5 seeds, bootstrap 95 % CI over
flights in brackets. Milestone 1: its single seed, same bootstrap.

| Set | Model | Milestone 1 | Round 2 (1/h budget in sim) | Round 2 at argmax |
|---|---|---|---|---|
| **Final fresh set** (15 flights, 2.02 h) | `gbm_px4` | 55.4 [36.2, 75.3] | **2.3 ± 0.8 [0.0, 6.0]** | 88.3 ± 3.8 |
| | `logreg_px4` | 125.7 [73.8, 176.2] | **7.0 ± 0.2 [3.0, 11.3]** | 169.9 ± 1.6 |
| | `cnn_px4` | 37.6 [20.8, 56.5] | 34.1 ± 6.0 [16.3, 59.5] | 153.0 ± 13.1 |
| First fresh set, as first evaluated (13 flights, 1.75 h) | `gbm_px4` | 30.4 [17.5, 46.2] | 11.3 ± 1.1 [3.7, 20.2] | 68.5 ± 5.8 |
| | `logreg_px4` | 114.6 [76.0, 160.7] | 9.2 ± 1.0 [2.8, 16.7] | 125.0 ± 1.5 |
| | `cnn_px4` | 36.1 [18.5, 57.0] | 24.9 ± 10.9 [11.0, 39.1] | 123.1 ± 11.4 |
| Development logs (5 flights, 0.45 h) | `gbm_px4` | 100.9 [78.6, 128.9] | 33.2 ± 3.3 [6.3, 58.6] | 100.5 ± 8.0 |
| | `logreg_px4` | 127.9 [60.9, 167.5] | 14.8 ± 2.0 [4.7, 20.3] | 202.8 ± 4.7 |
| | `cnn_px4` | 31.4 [22.3, 46.9] | 18.4 ± 6.2 [3.3, 33.0] | 186.2 ± 9.9 |

![False alarms, milestone 1 vs round 2](images/nav-detector/r2_false_alarms.png)

Reading it:

- **Hand features + gradient boosting transferred; the CNN did not.** On the final set
  `gbm_px4` alarms on 2–3 of 15 flights (3–7 alarms in 2 hours, depending on seed); `cnn_px4`
  alarms on 8–11 of 15 (54–86 alarms), and one flight alone gives it 27. Both were calibrated to
  the same budget in simulation (0.70 and 0.43 per hour on the simulated test flights).
- **The three sets disagree by more than their intervals suggest** (`gbm_px4`: 2.3, 11.3 and
  33.2 per hour). A bootstrap over 5–15 flights cannot see the variation between aircraft
  types, autopilot versions and days. A fair summary for `gbm_px4` is "a few to a few tens
  per hour on real flights, down from 30–100", not "2.3".
- **A sim-to-real gap remains.** A budget of one per hour in simulation becomes 2–34 per hour
  on real flights. With the first-fresh-set HDOP bug fixed, that set reads 11.9 / 11.5 / 22.2
  (`ml/results/v2/real_px4_fresh1_fixed.json`), so the bug was not the cause.
- **At the milestone-1 decision rule, round 2 is no better on real flights, and often worse**
  (right column). The detectors are now trained on a world where attacks hide in the noise,
  and a balanced classifier asked for its best guess calls "attack" often.
- **Most remaining false alarms are "jammed" calls** (final set, mean per seed: `gbm_px4` 3.6
  jammed and 1.0 spoofed, `cnn_px4` 54.6 and 14.2). In milestone 1 most were "spoofed".
- **The "all normal" assumption is not verified.** One development-log alarm coincides with a
  real collapse from 46 satellites to 9. Whether that was interference, a landing or a
  receiver fault, the log cannot say.

### Which change mattered (ablation)

The same `gbm_px4`, trained on smaller worlds (2,000 flights, 5 seeds each) with one
ingredient removed, each calibrated to the same budget on its own validation flights. Real-log
columns are false alarms per hour; "fresh" here is the first fresh set as first evaluated.

| Training world | Development logs | First fresh set | OOD sim: false alarms / h | OOD sim: jam detected | OOD sim: spoof detected |
|---|---|---|---|---|---|
| Full round-2 world | 37.7 ± 4.9 [6.3, 69.7] | 11.5 ± 2.5 [3.6, 20.6] | 2.9 ± 1.1 | 60 % | 10 % |
| GPS-only receivers | 28.3 ± 3.4 [4.3, 58.6] | 11.5 ± 2.4 [4.0, 21.5] | 1.4 ± 0.4 | 54 % | 3 % |
| Milestone-1-like clean air data | 45.8 ± 2.6 [16.3, 88.7] | 12.0 ± 1.9 [2.3, 26.6] | **35.3 ± 2.2** | 51 % | 75 % |
| No receiver hiccups | 42.2 ± 4.9 [9.4, 73.7] | 10.9 ± 1.7 [3.4, 19.4] | **10.1 ± 1.2** | 63 % | 17 % |

What this does and does not show:

- **On real logs, no single data ingredient is separable from noise.** All four variants land
  within each other's intervals. I cannot claim that multi-constellation modelling, or the
  air-data model, is what lowered the real-flight false-alarm rate.
- **What all four variants share is what moved the real-flight number:** the false-alarm
  budget (compare the two right-hand columns of the real-flight table: a factor of 3–40),
  validity masking, and ratio channels in place of absolute counts. These were not ablated
  separately. Milestone-1 models were not re-calibrated to a budget either; its `cnn_px4`
  already ran at 0.35 false alarms per hour in its own simulation, so for the CNN the
  comparison is roughly like for like, and it shows no real-flight gain.
- **In simulation the air-data model matters a great deal.** A detector trained on clean air
  and then flown in rough air raises 35 false alarms per hour where it expected one. Its 75 %
  spoof detection is the same effect: it alarms on turbulence, and some of those flights are
  spoofed.

### What improved, and what did not

Improved:
1. **Real-flight false alarms for the hand-feature models**: 55 → 2.3 per hour
   (`gbm_px4`) and 126 → 7.0 (`logreg_px4`) on the final fresh set, with the same direction
   on the two other sets.
2. **The simulator now resembles real flights** in the statistics a detector leans on
   (table above), on logs it was calibrated to and, mostly, on logs it was not.
3. **The shortcuts are gone by construction**: no absolute satellite count or HDOP in any
   model; spoofers whose C/N0 looks normal are in the training world; garbage receiver
   output is masked. `cnn_full`, which found 2 % of milestone 1's OOD spoofers, finds 21 % of
   round 2's (73 % at argmax), though those are two different OOD worlds.
4. **The numbers carry uncertainty**: seed spread is small for the tree models (macro-F1
   ± 0.003) and larger for the CNN (± 0.02–0.03; its real-log alarm count varies 54–86 across
   seeds).

Not improved, or worse:
1. **The CNN on real flights**: 38 → 34 per hour. Raw windows transfer worse than 16 hand
   features, and the classic baseline again beats the network in simulation too (0.899 vs
   0.867 macro-F1).
2. **Detection, once held to a false-alarm budget in a realistic world.** Without C/N0:
   58 % of jammers (median 11–13 s late) and 19–50 % of spoofers. A satellite count that
   flickers on its own hides weak jamming, which without C/N0 is invisible until satellites
   drop; a 1–5 m/s drag-off hides inside a 2–5 m/s GNSS-vs-air residual.
3. **Careful, slow spoofers are essentially undetected**: 5–7 % without C/N0, 21–29 % with it.
   A 10 s window cannot separate a 0.5 m/s pull from a wind change. That needs evidence
   accumulated over minutes in the position domain, which is the outage navigator's job.
4. **The sim-to-real gap is narrower, not closed** (1 per hour budgeted, 2–34 measured).

### Limitations (round 2)

- **Real-flight evidence is 2.0 + 1.75 + 0.45 flight-hours of false alarms only.** There is
  still no labelled real jamming or spoofing. Nothing here supports a claim about detection
  on real hardware.
- **19 of the 47 fresh logs downloaded were unusable** (16 had no cruise segment of 60 s above
  10 m/s, 3 lacked an airspeed or barometer topic), so the target of 15 flights was only
  just met, by the second batch. The two fresh downloads are 1.11 GB on the training machine
  (1.27 GB with the development logs), above the 1 GB limit set for this work.
- **Flight profile mismatch.** Real flights turn and accelerate about twice as hard as the
  simulated ones; the simulated IMU-vs-GNSS disagreement is about half that of the fresh
  flights. Take-off, landing and loiter are still absent.
- **Milestone 1 vs round 2 in simulation is not like for like**: different worlds, different
  spoofing label, different decision rule. The like-for-like comparison is the real-log table.
- **The 10 m alert limit and the 1/h budget are choices.** Both are reported with the
  alternative (latency from the limit is stated as such; `@argmax` rows are in every table),
  but a different limit or budget would move every detection number.
- **Ablation is partial**: one model, smaller training sets, data ingredients only; on real
  logs its differences are inside the noise.
- **Compute**: CNN training was cut to 150,000 windows and 6 epochs per model to fit five
  seeds and one retraining; validation macro-F1 was still rising slowly at the last epoch.
- Everything listed under milestone 1 that round 2 did not change still holds: free-space
  jamming with one antenna gain, no terrain, no AGC signature, no jam-then-spoof, open-loop
  attacks, EKF yaw used as heading, no C/N0 in stock PX4 logs.
- `tests/test_cot_transport.py::test_tcp_loopback_send_and_framed_receive` (untouched code)
  failed once in about ten local runs of the sim suite and passed on rerun.

### Hooks for what comes next

- **An adversary that tunes spoofing parameters** needs a fast, seedable function from attack
  parameters to a detector score. `sortie.sensors.flight.render(truth, suite, seed,
  spoofer=...)` renders one flight (about 0.06–0.2 s) with a separate random stream per
  sensor, so two spoofers are compared under identical IMU, air-data and wind noise.
  `sortie_ml.attack_score.score_spoofer(model, set, truth, suite, spoofer, seed, threshold)`
  wraps it: detected or not, latency, highest P(spoofed), and the position error achieved.
  `Spoofer` is a frozen dataclass of nine numbers (drift, direction, ramp, scope, C/N0 offset
  and spread, satellites dropped, noise scale). Missing: batching across flights, a
  differentiable path (the simulator is numpy), scoring with the tree models (CNN only), and
  any cost on the attacker other than being detected.
- **A Gymnasium environment for a response policy** needs per-step observations from a live
  rollout. Not there yet: sensors are rendered for a whole flight after Sortie's engine has
  flown it, and attacks do not feed back into the trajectory. What helps: the channel builder
  is causal (the wind estimate and the baselines only look backwards), so a step-wise wrapper
  is possible; the detector already runs on sliding windows at 1 Hz. What must be built: a
  step-wise sensor state (the noise processes are generated as whole arrays), a hook in
  `sortie.engine` so the autopilot navigates on the *reported* position, and the env itself.

### Round-2 artifacts

In the repo, `ml/results/v2/`: `summary.json` (all simulation numbers), `seed_<s>/` (each
seed's `metrics.json` with its thresholds, and both CNN weight files, ~120 KB each),
`realism_dev.json`, `realism_test.json`, `real_px4_dev.json`, `real_px4_test.json` (final
fresh set), `real_px4_fresh1.json` and `real_px4_fresh1_fixed.json` (first fresh set, before
and after the HDOP fix), the `*_v1.json` twins (milestone-1 models on the same logs),
`real_px4_dev_iter1.json` (development logs before the latency/acquisition iteration),
`ablation.json`, and the log lists `px4_logs_test.json` / `px4_logs_fresh1.json` with each
log's public ID and whether it was usable. Plots: `docs/images/nav-detector/r2_*.png`.

On the training machine (a 2013 Mac Pro, 4 threads; not in git): `~/sortie-ml-data/in_v2`,
`ood_v2`, `abl_*` (datasets), `results_v2/seed_<s>/baselines_{full,px4}.pkl` (scikit-learn
models, kept out of a public repo) and `per_flight_*.npz` (per-flight outcomes behind the
confidence intervals), and the logs in `px4/logs` (development), `px4/logs_test` (first fresh
set) and `px4/logs_test2` (final fresh set). Compute for round 2 was about 3.4 hours in total,
including an aborted first training run (21 min) and the retraining after the development-log
iteration: data generation 6 min per world pair, 54 min for the final five seeds (155 s per
CNN, 25 s per pair of baselines, the rest scoring), 26 min for the ablation.

PX4 logs: © PX4 contributors, from [logs.px4.io](https://logs.px4.io), licensed CC-BY;
downloaded with one request every 6 s.
