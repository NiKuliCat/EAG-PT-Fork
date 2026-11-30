"""Verify and extract one registered research archive on the experiment host."""

import argparse
import hashlib
from pathlib import Path, PurePosixPath
import shutil
import tempfile
import zipfile


ARCHIVES = {
    "FR": "d42179f5bdca2d3b9ca2d08583ee60984ee87d2101282cf7b311a729f3e75223",
    "SelfCaptured": "66a96d30e8f6587a80dffe30c130c3b6b55e5c60d9f37bf6ee948f06d6e86f0f",
}


def extract(archive, destination):
    name = archive.stem
    with archive.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != ARCHIVES[name]:
            raise ValueError(f"Archive does not match registered SHA-256: {name}")
    destination.mkdir(parents=True, exist_ok=True)
    target = destination / name
    if target.exists():
        raise FileExistsError(target)
    with tempfile.TemporaryDirectory(dir=destination, prefix=".unpack-") as work:
        staging = Path(work)
        with zipfile.ZipFile(archive) as packed:
            count = 0
            for entry in packed.infolist():
                parts = PurePosixPath(entry.filename).parts
                if not parts or parts[0] == "__MACOSX" or any(p.startswith("._") for p in parts):
                    continue
                if (parts[0] != name or ".." in parts or "\\" in entry.filename
                        or (entry.external_attr >> 16) & 0o170000 == 0o120000):
                    raise ValueError(f"Unexpected archive member {entry.filename}")
                path = staging.joinpath(*parts)
                if entry.is_dir():
                    path.mkdir(parents=True, exist_ok=True)
                else:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    with packed.open(entry) as origin, path.open("xb") as out:
                        shutil.copyfileobj(origin, out)
                    count += 1
        (staging / name).rename(target)
    print(name, ARCHIVES[name], count, target)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("destination", type=Path)
    args = p.parse_args()
    extract(args.archive, args.destination)
