"""Simulated GNSS interference: what a jammer or spoofer does to a receiver's measurements.

This models EFFECTS on a receiver for detector training. It is not, and contains nothing
about, how to build or operate a transmitter; jamming or spoofing GNSS is illegal in most
countries (in the US: 47 U.S.C. 302a, 333). See docs/nav-detector.md.

Jamming (link budget, free space):
  J/S [dB] = EIRP_j - FSPL(r) + G_rx,j - S,  FSPL(r) = 20 log10(4 pi r / lambda_L1)
  S = -158.5 dBW, the minimum received GPS L1 C/A power (IS-GPS-200).
  G_rx,j = -10 dB: a GNSS patch antenna points up, so a ground jammer arrives near or below
  the horizon where the antenna has little gain (assumption; real patterns vary -5..-20 dB).
  Effective C/N0 under interference (Kaplan & Hegarty, Understanding GPS/GNSS, 3rd ed., ch. 9):
  1 / (C/N0)_eff = 1 / (C/N0) + (J/S) / (Q * Rc),  Rc = 1.023 MHz (C/A chip rate),
  Q = spectral separation factor (about 1 for a narrowband tone, 2 for wideband noise).
  So C/N0 falls smoothly as the drone approaches (1/r^2 in power), then satellites drop out
  below the tracking threshold, then the fix is lost.

Multi-constellation simplification: the jammer is treated as one interferer covering the whole
upper L band (1559-1610 MHz: BeiDou B1I, GPS L1, Galileo E1, GLONASS G1) with the SAME
received power in every signal's band and the GPS L1 path loss. Each constellation still has
its own minimum signal power and chip rate (constellations.py), so J/S and the spreading gain
differ per constellation. A real jammer's spectrum is not flat, and GLONASS's FDMA channels
sit 27 MHz above L1; neither is modelled. Dual-band (L5/E5) receivers are not modelled.

Spoofing ("drag-off"): the receiver locks onto counterfeit signals at `on_sec`; the reported
position then slides away from the truth at a speed that ramps up to `drift_mps` over
`ramp_sec` (a smooth take-over, so the autopilot isn't jolted). Two scopes:
- "all": every tracked constellation is counterfeit, so the whole fix moves.
- "gps": only GPS is counterfeit and the other constellations stay authentic. A receiver's
  least-squares fix is then a blend, pulled by roughly the spoofed share of its satellites,
  and its measurements disagree with each other (gnss_spoof.py).
The counterfeit C/N0 is set RELATIVE to the authentic sky (`cn0_offset_db`, `cn0_spread_db`):
a crude spoofer is several dB stronger and unusually uniform, a careful one looks normal.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

SPEED_OF_LIGHT_MPS = 299_792_458.0
GPS_L1_HZ = 1_575.42e6
L1_WAVELENGTH_M = SPEED_OF_LIGHT_MPS / GPS_L1_HZ
GPS_L1_MIN_RECEIVED_DBW = -158.5
CA_CHIP_RATE_HZ = 1.023e6
JAMMER_RX_ANTENNA_GAIN_DB = -10.0
MIN_RANGE_M = 1.0
# A sample counts as "jammed" once interference costs this much C/N0 (about half the
# signal-to-noise ratio); weaker interference is labelled normal because it is not detectable.
JAM_LABEL_DB = 3.0
SPOOF_SCOPES: tuple[str, ...] = ("gps", "all")
# A sample counts as "spoofed" once the counterfeit signals have pulled the reported position
# this far from where an honest receiver would put it. It is the spoofing twin of JAM_LABEL_DB
# and the idea of a horizontal alert limit in GNSS integrity monitoring: a fault matters, and
# the time-to-alert clock starts, when the position error passes the limit. 10 m is about five
# times a normal horizontal fix error (assumption). A weak attack that never gets there (a slow
# GPS-only spoof against a 40-satellite receiver) is not labelled an attack at all.
SPOOF_ALERT_LIMIT_M = 10.0


@dataclass(frozen=True)
class Jammer:
    north_m: float
    east_m: float
    alt_m: float
    eirp_dbw: float
    on_sec: float
    q_factor: float = 2.0

    def __post_init__(self) -> None:
        if self.q_factor <= 0:
            raise ValueError("q_factor must be positive")


@dataclass(frozen=True)
class Spoofer:
    on_sec: float
    drift_mps: float
    drift_dir_deg: float
    ramp_sec: float
    scope: str = "all"  # which constellations are counterfeit, see SPOOF_SCOPES
    cn0_offset_db: float = 0.0  # counterfeit mean C/N0 minus the authentic mean
    cn0_spread_db: float = 3.0  # satellite-to-satellite spread of the counterfeit C/N0
    sats_dropped: int = 0  # in-view satellites the spoofer fails to reproduce
    noise_scale: float = 1.0  # spoofed position/velocity noise relative to a real fix

    def __post_init__(self) -> None:
        if self.drift_mps < 0 or self.ramp_sec <= 0 or self.cn0_spread_db < 0:
            raise ValueError("spoofer drift >= 0, ramp > 0 and spread >= 0 are required")
        if self.scope not in SPOOF_SCOPES:
            raise ValueError(f"spoofer scope must be one of {SPOOF_SCOPES}")
        if self.sats_dropped < 0 or self.noise_scale < 0:
            raise ValueError("spoofer needs sats_dropped >= 0 and noise_scale >= 0")


def free_space_loss_db(range_m: np.ndarray) -> np.ndarray:
    """Free-space path loss at GPS L1. Ranges under 1 m are clamped to 1 m."""
    clamped = np.maximum(np.asarray(range_m, dtype=float), MIN_RANGE_M)
    return 20.0 * np.log10(4.0 * math.pi * clamped / L1_WAVELENGTH_M)


def jam_to_signal_db(
    jammer: Jammer, t_sec: np.ndarray, north_m: np.ndarray, east_m: np.ndarray, alt_m: np.ndarray
) -> np.ndarray:
    """J/S against GPS L1 C/A at the drone for each sample; -inf before the jammer is on.

    For another constellation add (GPS_L1_MIN_RECEIVED_DBW - its min_received_dbw).
    """
    d_n, d_e, d_u = north_m - jammer.north_m, east_m - jammer.east_m, alt_m - jammer.alt_m
    range_m = np.sqrt(d_n**2 + d_e**2 + d_u**2)
    js = (
        jammer.eirp_dbw
        - free_space_loss_db(range_m)
        + JAMMER_RX_ANTENNA_GAIN_DB
        - GPS_L1_MIN_RECEIVED_DBW
    )
    return np.where(np.asarray(t_sec) >= jammer.on_sec, js, -np.inf)


def effective_cn0_dbhz(
    cn0_dbhz: np.ndarray,
    js_db: np.ndarray,
    q_factor: float,
    chip_rate_hz: np.ndarray | float = CA_CHIP_RATE_HZ,
) -> np.ndarray:
    """C/N0 after interference (Kaplan & Hegarty). js_db = -inf means no interference."""
    noise = 10.0 ** (-np.asarray(cn0_dbhz) / 10.0)
    interference = 10.0 ** (np.asarray(js_db) / 10.0) / (q_factor * np.asarray(chip_rate_hz))
    return -10.0 * np.log10(noise + interference)


def spoof_offset(
    spoofer: Spoofer, t_sec: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(offset_n, offset_e, drift_vel_n, drift_vel_e) the spoofer adds; zero before on_sec.

    Drift speed ramps linearly from 0 to drift_mps over ramp_sec, then holds, so the offset
    grows as v*tau^2/(2*ramp) during the ramp and v*(tau - ramp/2) after it.
    """
    tau = np.maximum(np.asarray(t_sec) - spoofer.on_sec, 0.0)
    ramp = spoofer.ramp_sec
    speed = spoofer.drift_mps * np.minimum(tau / ramp, 1.0)
    distance = np.where(
        tau < ramp,
        spoofer.drift_mps * tau**2 / (2.0 * ramp),
        spoofer.drift_mps * (tau - ramp / 2.0),
    )
    direction = math.radians(spoofer.drift_dir_deg)
    cos_d, sin_d = math.cos(direction), math.sin(direction)
    return distance * cos_d, distance * sin_d, speed * cos_d, speed * sin_d
