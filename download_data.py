"""Download bank-additional.csv (4,119 rows) from the official UCI repository.

Usage:  python download_data.py
If your network blocks the download, fetch the zip manually from
https://archive.ics.uci.edu/dataset/222/bank+marketing and place
bank-additional/bank-additional.csv at data/bank-additional.csv.
"""
from __future__ import annotations

import io
import sys
import urllib.request
import zipfile

from termsight import config

URL = "https://archive.ics.uci.edu/static/public/222/bank+marketing.zip"
TARGET_NAME = "bank-additional.csv"  # NOT bank-additional-full.csv (41k rows)


def find_csv(zf: zipfile.ZipFile) -> bytes | None:
    """UCI ships nested zips (bank+marketing.zip -> bank-additional.zip -> csv)."""
    for name in zf.namelist():
        if name.endswith("/" + TARGET_NAME) or name == TARGET_NAME:
            return zf.read(name)
    for name in zf.namelist():
        if name.endswith(".zip"):
            found = find_csv(zipfile.ZipFile(io.BytesIO(zf.read(name))))
            if found:
                return found
    return None


def main() -> int:
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    if config.DATA_FILE.exists():
        print(f"Already present: {config.DATA_FILE}")
        return 0
    print(f"Downloading {URL} ...")
    request = urllib.request.Request(URL, headers={"User-Agent": "termsight-data-fetch"})
    with urllib.request.urlopen(request, timeout=60) as resp:
        payload = resp.read()
    csv_bytes = find_csv(zipfile.ZipFile(io.BytesIO(payload)))
    if csv_bytes is None:
        print("Could not find bank-additional.csv inside the archive.", file=sys.stderr)
        return 1
    config.DATA_FILE.write_bytes(csv_bytes)
    rows = csv_bytes.count(b"\n") - 1
    print(f"Saved {config.DATA_FILE} ({rows} data rows; expected 4119)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
