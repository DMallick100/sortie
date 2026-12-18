import json
from pathlib import Path
from typing import Any

import pytest

FIXTURE = Path(__file__).parent / "fixtures" / "sample-mission.json"


@pytest.fixture
def mission_json() -> dict[str, Any]:
    """The web app's sample mission, as the browser would send it."""
    return json.loads(FIXTURE.read_text())
