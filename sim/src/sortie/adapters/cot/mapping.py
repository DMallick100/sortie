"""Sortie track kinds <-> CoT type strings, `how` codes, and the altitude conversion.

CoT types are MIL-STD-2525 paths: `a-f-A-M-F-Q` = atom (a real thing), friend (f), air (A),
military (M), fixed wing (F), UAV (Q). Values checked against the FreeTAKServer CoT type table
(COTTypes.xml aligned to MIL-STD-2525) and published TAK examples; see docs/day-09.md.
"""

from __future__ import annotations

from dataclasses import dataclass

from sortie.adapters.cot.event import CotError
from sortie.domain import TrackKind

TYPE_FRIENDLY_UAV = "a-f-A-M-F-Q"  # friendly military fixed-wing UAV
TYPE_CIVIL_AIRCRAFT = "a-n-A-C"  # neutral civil aircraft (we don't know fixed vs rotary wing)
TYPE_UNKNOWN_GROUND = "a-u-G"  # unknown ground thing, e.g. a camera detection
# Tasks: an operator drops a point of interest (spot map "SPI" point) and sends it to one of our
# drones by callsign. Any TAK client can make one; no plugin needed.
TYPE_INVESTIGATE_TASK = "b-m-p-s-p-i"

HOW_GPS = "m-g"  # machine-generated, GPS-derived: a real drone's own position report
HOW_SIMULATED = "m-s"  # machine-generated, simulated: what a rehearsal publishes
HOW_HUMAN_ENTERED = "h-e"  # human-entered estimate: an operator's map click

KIND_TO_TYPE: dict[TrackKind, str] = {
    TrackKind.FRIENDLY_UAS: TYPE_FRIENDLY_UAV,
    TrackKind.AIRCRAFT: TYPE_CIVIL_AIRCRAFT,
    TrackKind.DETECTION: TYPE_UNKNOWN_GROUND,
}

ATOM = "a"
AIR = "A"
FRIENDLY_AFFILIATIONS = frozenset({"f", "a"})  # friend, assumed friend
# pending, unknown, suspect, hostile, joker, faker: things worth reporting as detections
DETECTION_AFFILIATIONS = frozenset({"p", "u", "s", "h", "j", "k"})
UAV_FUNCTION_CODES = frozenset({"Q", "q"})  # a-x-A-M-F-Q, a-x-A-M-H-Q, a-x-A-C-F-q
UAV_FUNCTION_INDEX = 5

# Geoid height (EGM96) near KLAF, Lafayette, Indiana: the WGS84 ellipsoid is about 33 m ABOVE
# mean sea level there, so HAE = MSL - 33 m. It varies worldwide from about -106 to +85 m.
GEOID_UNDULATION_KLAF_M = -33.0


def kind_for_type(cot_type: str) -> TrackKind:
    """Which Sortie track kind a CoT atom becomes. Raises CotError for anything else."""
    parts = cot_type.split("-")
    if parts[0] != ATOM or len(parts) < 3:
        raise CotError(f"CoT type {cot_type} is not a position report (a-...)")
    affiliation, dimension = parts[1], parts[2]
    if dimension == AIR:
        is_uav = len(parts) > UAV_FUNCTION_INDEX and parts[UAV_FUNCTION_INDEX] in UAV_FUNCTION_CODES
        if affiliation in FRIENDLY_AFFILIATIONS and is_uav:
            return TrackKind.FRIENDLY_UAS
        return TrackKind.AIRCRAFT
    if affiliation in DETECTION_AFFILIATIONS:
        return TrackKind.DETECTION
    raise CotError(
        f"CoT type {cot_type} isn't something Sortie tracks: it ingests aircraft and "
        "non-friendly ground or sea contacts"
    )


@dataclass(frozen=True)
class AltitudeReference:
    """Converts Sortie altitudes to CoT `hae` and back.

    Sortie's alt_m is height above the launch area (see docs/day-07.md). Adding the launch
    area's elevation gives height above mean sea level (MSL); adding the geoid undulation N
    gives height above the WGS84 ellipsoid (HAE), which is what CoT's `hae` means:
        hae = alt_m + ground_elevation_m + geoid_undulation_m
    """

    ground_elevation_m: float = 0.0
    geoid_undulation_m: float = GEOID_UNDULATION_KLAF_M

    def to_hae(self, alt_m: float) -> float:
        return alt_m + self.ground_elevation_m + self.geoid_undulation_m

    def from_hae(self, hae_m: float) -> float:
        return hae_m - self.ground_elevation_m - self.geoid_undulation_m
