"""The four global constellations a small-drone receiver tracks on L1, and receiver classes.

Per constellation (open-service L1-band signal):
  signal         min received power   chip rate     source
  GPS L1 C/A     -158.5 dBW           1.023 Mcps    IS-GPS-200
  GLONASS L1OF   -161.0 dBW           0.511 Mcps    GLONASS ICD L1/L2, ed. 5.1
  Galileo E1 OS  -157.25 dBW          1.023 Mcps    Galileo OS SIS ICD (E1-B + E1-C)
  BeiDou B1I     -163.0 dBW           2.046 Mcps    BDS-SIS-ICD-B1I
The chip rate sets the spreading gain against interference (attacks.effective_cn0_dbhz).

Assumptions (typical values, not from one receiver's datasheet):
- `cn0_offset_db` / `cn0_spread_db`: how a constellation's C/N0 tends to sit relative to GPS
  on the same antenna (GLONASS and BeiDou B1I usually read 1-2 dB lower and vary more).
- `used`: satellites of that constellation used in the fix under open sky at mid-latitudes.
  Summed over all four that is 18-45, the range logged by multi-constellation receivers on
  public PX4 flights (27-46 in the five development logs).
- HDOP follows the satellite count: HDOP = geometry * HDOP_GAIN / sqrt(n - 3), n satellites
  used, geometry = a per-flight sky factor around 1. HDOP_GAIN = 2.7 reproduces the
  development logs (27 satellites -> 0.55, 31 -> 0.51, 45 -> 0.42) and gives ~1.0-1.2 for a
  GPS-only fix with 8-10 satellites.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

HDOP_GAIN = 2.7
MIN_SATS_FOR_DOP = 3
MIN_SATS_FOR_FIX = 4


@dataclass(frozen=True)
class Constellation:
    name: str
    min_received_dbw: float
    chip_rate_hz: float
    cn0_offset_db: float
    cn0_spread_db: float
    used: tuple[int, int]


GPS = Constellation("gps", -158.5, 1.023e6, 0.0, 3.0, (7, 12))
GLONASS = Constellation("glonass", -161.0, 0.511e6, -2.0, 3.5, (4, 9))
GALILEO = Constellation("galileo", -157.25, 1.023e6, 0.0, 3.0, (4, 10))
BEIDOU = Constellation("beidou", -163.0, 2.046e6, -1.5, 4.0, (3, 14))

# What the receiver tracks. "gps_only" is a legacy single-constellation unit, "dual" a
# GPS+GLONASS unit (u-blox M8 era default), "multi" a current four-constellation L1 receiver.
RECEIVER_CLASSES: dict[str, tuple[Constellation, ...]] = {
    "gps_only": (GPS,),
    "dual": (GPS, GLONASS),
    "multi": (GPS, GLONASS, GALILEO, BEIDOU),
}
RECEIVER_CLASS_NAMES: tuple[str, ...] = tuple(RECEIVER_CLASSES)


def satellite_count_range(receiver_class: str) -> tuple[int, int]:
    """Fewest and most satellites a receiver class has in view (before masking)."""
    members = constellations_of(receiver_class)
    return sum(c.used[0] for c in members), sum(c.used[1] for c in members)


def constellations_of(receiver_class: str) -> tuple[Constellation, ...]:
    if receiver_class not in RECEIVER_CLASSES:
        raise ValueError(
            f"unknown receiver class {receiver_class!r}; choose from {RECEIVER_CLASS_NAMES}"
        )
    return RECEIVER_CLASSES[receiver_class]


@dataclass(frozen=True, eq=False)
class Sky:
    """The satellites in view for one flight. Arrays have one entry per satellite."""

    constellations: tuple[Constellation, ...]
    member: np.ndarray  # index into `constellations`
    base_cn0_dbhz: np.ndarray

    @property
    def count(self) -> int:
        return len(self.member)

    def per_satellite(self, attribute: str) -> np.ndarray:
        """A Constellation attribute spread out to one value per satellite."""
        return np.array([getattr(c, attribute) for c in self.constellations])[self.member]

    def is_member(self, name: str) -> np.ndarray:
        names = np.array([c.name for c in self.constellations])
        return names[self.member] == name


def sample_sky(
    rng: np.random.Generator,
    receiver_class: str,
    cn0_mean_dbhz: float,
    cn0_limits_dbhz: tuple[float, float],
) -> Sky:
    members = constellations_of(receiver_class)
    counts = [int(rng.integers(c.used[0], c.used[1] + 1)) for c in members]
    member = np.repeat(np.arange(len(members)), counts)
    offset = np.array([c.cn0_offset_db for c in members])[member]
    spread = np.array([c.cn0_spread_db for c in members])[member]
    base = np.clip(rng.normal(cn0_mean_dbhz + offset, spread), *cn0_limits_dbhz)
    return Sky(constellations=members, member=member, base_cn0_dbhz=base)


def hdop_for_count(num_sats: np.ndarray, geometry: float) -> np.ndarray:
    """HDOP of a fix with `num_sats` satellites (see module docstring). Needs num_sats >= 4."""
    if geometry <= 0:
        raise ValueError("geometry must be positive")
    spare = np.maximum(np.asarray(num_sats, dtype=float) - MIN_SATS_FOR_DOP, 1.0)
    return geometry * HDOP_GAIN / np.sqrt(spare)
