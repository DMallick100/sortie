"""Pick and download a few public fixed-wing PX4 logs from Flight Review (logs.px4.io).

  python -m sortie_ml.px4.fetch --index dbinfo.json --out DIR [--max 5]

The public logs are licensed CC-BY by PX4 (docs.px4.io, "Statistical Flight Log Analysis").
This follows PX4's own download_logs.py etiquette: few files, one request every 6 s. Only
logs flagged public in the database index are ever requested.
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
import time
import urllib.request
from pathlib import Path

INDEX_URL = "https://review.px4.io/dbinfo"
REQUEST_DELAY_SEC = 6.0
MAX_FILE_BYTES = 40 * 1024 * 1024
MAX_TOTAL_BYTES = 200 * 1024 * 1024
DURATION_SEC = (300, 1800)
MAX_CANDIDATES = 40
USER_AGENT = "sortie-nav-detector/0.1 (research; small sample)"
FIXED_WING = "Fixed Wing"
AUTO_MISSION_MODE = 3  # PX4 nav_state AUTO_MISSION: cruise legs, like Sortie's routes


def read_index(path: Path) -> list[dict]:
    raw = path.read_bytes()
    text = gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw
    entries = json.loads(text)
    if not isinstance(entries, list):
        raise ValueError("unexpected index format: expected a JSON list")
    return entries


def candidates(entries: list[dict]) -> list[dict]:
    """Real-hardware fixed-wing mission flights of moderate length with no logged errors."""

    def ok(e: dict) -> bool:
        return (
            e.get("mav_type") == FIXED_WING
            and "SITL" not in str(e.get("sys_hw", "")).upper()
            and DURATION_SEC[0] <= int(e.get("duration_s") or 0) <= DURATION_SEC[1]
            and int(e.get("num_logged_errors") or 0) == 0
            and not e.get("error_labels")
            and AUTO_MISSION_MODE in (e.get("flight_modes") or [])
            and str(e.get("ver_sw_release", "")).startswith(("v1.13", "v1.14", "v1.15", "v1.16"))
        )

    chosen = [e for e in entries if ok(e)]
    return sorted(chosen, key=lambda e: (e.get("log_date", ""), e["log_id"]), reverse=True)


def _request(url: str, method: str = "GET") -> urllib.request.Request:
    if not url.startswith("https://"):
        raise ValueError(f"refusing non-https URL {url!r}")
    return urllib.request.Request(url, method=method, headers={"User-Agent": USER_AGENT})


def remote_size(url: str) -> int | None:
    with urllib.request.urlopen(_request(url, "HEAD"), timeout=30) as response:
        length = response.headers.get("Content-Length")
    return int(length) if length else None


def download(url: str, target: Path) -> int:
    with urllib.request.urlopen(_request(url), timeout=120) as response:
        data = response.read(MAX_FILE_BYTES + 1)
    if len(data) > MAX_FILE_BYTES:
        raise ValueError(f"{url} is larger than {MAX_FILE_BYTES} bytes")
    target.write_bytes(data)
    return len(data)


def fetch(entries: list[dict], out_dir: Path, max_logs: int) -> list[dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    fetched, total = [], 0
    for entry in candidates(entries)[:MAX_CANDIDATES]:
        if len(fetched) >= max_logs:
            break
        url = entry["download_url"]
        time.sleep(REQUEST_DELAY_SEC)
        size = remote_size(url)
        if size is None or size > MAX_FILE_BYTES or total + size > MAX_TOTAL_BYTES:
            continue
        time.sleep(REQUEST_DELAY_SEC)
        total += download(url, out_dir / f"{entry['log_id']}.ulg")
        fetched.append(
            {
                k: entry.get(k)
                for k in (
                    "log_id",
                    "log_date",
                    "sys_hw",
                    "ver_sw_release",
                    "duration_s",
                    "airframe_name",
                )
            }
        )
        print(f"downloaded {entry['log_id']} ({size / 1e6:.1f} MB)")
    (out_dir / "logs.json").write_text(json.dumps(fetched, indent=2))
    return fetched


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download a few public PX4 fixed-wing logs")
    parser.add_argument("--index", type=Path, required=True, help=f"saved copy of {INDEX_URL}")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max", type=int, default=5)
    args = parser.parse_args(argv)
    if not 1 <= args.max <= 5:
        parser.error("--max must be between 1 and 5 (keep the sample small)")
    fetched = fetch(read_index(args.index), args.out, args.max)
    print(f"{len(fetched)} logs in {args.out}")
    return 0 if fetched else 1


if __name__ == "__main__":
    sys.exit(main())
