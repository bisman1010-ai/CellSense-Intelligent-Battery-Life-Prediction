"""Download the source repository only when the expected raw CSV is absent."""
from pathlib import Path
import shutil, urllib.request, zipfile

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
URL = "https://github.com/NumiKun/Battery-Remaining-Useful-Life/archive/refs/heads/main.zip"

def main():
    expected = RAW / "Dataset" / "battery_observations.csv"
    if expected.exists() and expected.stat().st_size > 1000:
        print(f"Raw data already present: {expected}")
        return
    RAW.mkdir(parents=True, exist_ok=True)
    archive = ROOT / "work" / "battery_rul_repository.zip"
    archive.parent.mkdir(exist_ok=True)
    print("Downloading", URL)
    urllib.request.urlretrieve(URL, archive)
    with zipfile.ZipFile(archive) as z:
        members = [m for m in z.namelist() if "/" in m]
        prefix = members[0].split("/", 1)[0] + "/"
        for member in members:
            if member.endswith("/"):
                continue
            target = RAW / member[len(prefix):]
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(member) as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst)
    if not expected.exists():
        raise RuntimeError("Download completed but observations CSV was not found")
    print("Downloaded raw data to", RAW)

if __name__ == "__main__":
    main()
