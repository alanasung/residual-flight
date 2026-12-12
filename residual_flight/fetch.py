"""Download ALFA's processed archive, check it, and keep only the CSV topics the project reads.

The archive is 272 MB, mostly ROS bags and MATLAB copies of the same data. The CSV subset is about a
tenth of that, so the archive is deleted after extraction unless --keep is given.
"""
import argparse
import hashlib
import urllib.request
import zipfile
from pathlib import Path

URL = "https://ndownloader.figshare.com/files/24095870"
MD5 = "792c36aef2fd1fd19a91a53e3b3dcfdf"  # as published in the KiltHub record
SHA256 = "02562756b9428aa24fbd27105f91687b38541ced8d5432766c14176573d0b4c9"

RAW = Path(__file__).resolve().parent.parent / "data" / "raw"
SUBSET = RAW / "csv_subset.zip"

TOPICS = (
    "mavros-nav_info-roll", "mavros-nav_info-pitch", "mavros-nav_info-yaw", "mavros-nav_info-velocity",
    "mavros-imu-data", "mavros-vfr_hud", "mavros-rc-out", "mavros-wind_estimation",
    "mavros-global_position-rel_alt",
    "failure_status-engines", "failure_status-aileron", "failure_status-rudder", "failure_status-elevator",
)


def digest(path, algorithm):
    h = hashlib.new(algorithm)
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def subset(archive, out):
    """Copy the wanted CSVs to a new zip. zipfile checks each member's CRC while reading."""
    with zipfile.ZipFile(archive) as a, zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as b:
        for item in a.infolist():
            if item.filename.endswith(tuple(f"-{t}.csv" for t in TOPICS)):
                b.writestr(item.filename, a.read(item))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--keep", action="store_true", help="keep the full archive")
    args = ap.parse_args()
    RAW.mkdir(parents=True, exist_ok=True)
    archive = RAW / "processed.zip"
    if not archive.exists():
        part = archive.with_suffix(".part")
        urllib.request.urlretrieve(URL, part)
        part.rename(archive)
    for algorithm, expected in (("md5", MD5), ("sha256", SHA256)):
        if digest(archive, algorithm) != expected:
            raise SystemExit(f"{archive.name}: {algorithm} does not match the published archive")
    subset(archive, SUBSET)
    if not args.keep:
        archive.unlink()
    print(f"wrote {SUBSET.name}, {SUBSET.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
