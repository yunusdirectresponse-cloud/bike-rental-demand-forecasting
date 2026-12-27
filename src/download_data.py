"""Download the official UCI Bike Sharing archive and record checksums."""
import hashlib
import json
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
URL = "https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip"


def checksum(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    response = requests.get(URL, timeout=60)
    response.raise_for_status()
    archive_path = RAW / "bike-sharing-dataset.zip"
    archive_path.write_bytes(response.content)
    with zipfile.ZipFile(archive_path) as archive:
        matches = [name for name in archive.namelist() if name.endswith("hour.csv")]
        if not matches:
            raise FileNotFoundError("hour.csv was not present in the UCI archive")
        csv_path = RAW / "hour.csv"
        csv_path.write_bytes(archive.read(matches[0]))
    manifest = {
        "source_url": URL,
        "archive_sha256": checksum(archive_path),
        "hour_csv_sha256": checksum(csv_path),
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
        "archive_member": matches[0],
    }
    (RAW / "source_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Saved {csv_path}")
    print(f"SHA-256: {manifest['hour_csv_sha256']}")


if __name__ == "__main__":
    main()
