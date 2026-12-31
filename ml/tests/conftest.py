"""Tiny generated datasets shared by the ml tests (seconds to build)."""

from pathlib import Path

import pytest
from sortie.sensors.dataset import main as generate_main


@pytest.fixture(scope="session")
def tiny_dirs(tmp_path_factory) -> tuple[Path, Path]:
    root = tmp_path_factory.mktemp("data")
    in_dir, ood_dir = root / "in", root / "ood"
    assert generate_main(["--runs", "30", "--out", str(in_dir), "--seed", "1"]) == 0
    assert (
        generate_main(["--runs", "9", "--out", str(ood_dir), "--seed", "2", "--preset", "ood"]) == 0
    )
    return in_dir, ood_dir
