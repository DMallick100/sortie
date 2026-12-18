"""Run a mission from the command line: uv run python -m sortie path/to/mission.json"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from sortie.engine import simulate
from sortie.mission_io import mission_from_dict


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print("usage: python -m sortie <mission.json>", file=sys.stderr)
        return 2
    mission = mission_from_dict(json.loads(Path(argv[1]).read_text()))

    started = time.perf_counter()
    result = simulate(mission)
    wall_sec = time.perf_counter() - started

    sim_sec = result.final.t_sec
    print(
        f"{mission.name}: {sim_sec:.0f}s of flight simulated in {wall_sec:.3f}s "
        f"({sim_sec / max(wall_sec, 1e-9):.0f}x real time)"
    )
    for v in result.final.vehicles:
        print(
            f"  {v.asset_id}: {v.status}, flew {v.distance_flown_m / 1000:.2f} km, "
            f"battery {v.battery_frac:.0%}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
