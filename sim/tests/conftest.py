import json
import os
from pathlib import Path
from typing import Any

import pytest

FIXTURE = Path(__file__).parent / "fixtures" / "sample-mission.json"

# Tests must never put CoT on a real network: drop any CoT settings from the developer's shell
# before sortie.server (which reads them at import) is imported.
for _name in ("SORTIE_COT_URL", "SORTIE_GROUND_ELEVATION_M", "SORTIE_GEOID_UNDULATION_M"):
    os.environ.pop(_name, None)


@pytest.fixture
def mission_json() -> dict[str, Any]:
    """The web app's sample mission, as the browser would send it."""
    return json.loads(FIXTURE.read_text())
