"""Download the UCI Bike Sharing zip and put hour.csv in data/raw/."""

import hashlib
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

URL = "https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip"
SHA256 = "e03de4ee4ef4dc376ac6e04bf829673c6269e8eba5c60fa121640fa2f829504f"
OUT = Path(__file__).resolve().parents[1] / "data" / "raw" / "hour.csv"


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main() -> int:
    if OUT.exists() and digest(OUT.read_bytes()) == SHA256:
        print(f"{OUT} already present, sha256 ok")
        return 0
    print(f"downloading {URL}")
    request = urllib.request.Request(URL, headers={"User-Agent": "bikecast/0.1"})
    with urllib.request.urlopen(request, timeout=120) as response:
        blob = response.read()
    with zipfile.ZipFile(io.BytesIO(blob)) as archive:
        data = archive.read("hour.csv")
    got = digest(data)
    if got != SHA256:
        print(f"unexpected sha256: {got}", file=sys.stderr)
        return 1
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_bytes(data)
    print(f"saved {OUT}  sha256 {got[:12]}...")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
