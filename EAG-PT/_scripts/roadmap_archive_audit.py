"""Register real camera identities and verify radiance headers without reading test pixels."""

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import struct
from zipfile import ZipFile

import numpy as np


def exr_header(stream):
    if stream.read(4) != b"\x76\x2f\x31\x01":
        raise ValueError("Invalid EXR magic")
    stream.read(4)

    def string():
        result = bytearray()
        for _ in range(1024):
            b = stream.read(1)
            if b == b"\0":
                return result.decode("ascii")
            if not b:
                break
            result.extend(b)
        raise ValueError("Corrupt EXR attribute")

    attrs = {}
    while name := string():
        string()
        length, = struct.unpack("<I", stream.read(4))
        if length > 1 << 20:
            raise ValueError(f"Oversized EXR attribute {name}")
        attrs[name] = stream.read(length)
    xmin, ymin, xmax, ymax = struct.unpack("<4i", attrs["dataWindow"])
    channels = {}
    attr = attrs["channels"]
    while attr != b"\0":
        name, attr = attr.split(b"\0", 1)
        dtype, _, xs, ys = struct.unpack("<iB3xii", attr[:16])
        channels[name.decode("ascii")] = [dtype, xs, ys]
        attr = attr[16:]
    if not all(channels.get(c, [0])[0] in (1, 2) for c in ("R", "G", "B")):
        raise ValueError(f"Missing floating-point RGB: {channels}")
    return {"window": [xmin, ymin, xmax, ymax], "size": [xmax-xmin+1, ymax-ymin+1],
            "channels": channels, "chromaticities": attrs.get("chromaticities", b"").hex() or None,
            "exposureTime": attrs.get("expTime", b"").hex() or None}


def audit(archive, output):
    with archive.open("rb") as f:
        archive_hash = hashlib.file_digest(f, "sha256").hexdigest()
    with ZipFile(archive) as z:
        members = set(z.namelist())
        inputs = sorted(n for n in members if n.endswith("/transforms.json") and "__MACOSX" not in n)
        originals = [n for n in inputs if "-relighted-" not in n]
        if not originals:
            raise ValueError("No original camera transforms in archive")
        for source in originals:
            root = str(PurePosixPath(source).parent)
            dataset = json.loads(z.read(source))
            names = [r["file_name"] for r in dataset["frames"]]
            if not names or len(names) != len(set(names)):
                raise ValueError(f"Ambiguous camera names in {source}")
            splits = {"train": [], "dev": [], "test": []}
            for i, name in enumerate(names):
                splits["test" if i % 8 == 0 else "dev" if i % 8 == 4 else "train"].append(name)
            lights = {}
            reference = {f["file_name"]: np.asarray(f["transform_matrix"]) for f in dataset["frames"]}
            original_headers = {}
            for candidate in [source, *(n for n in inputs if n.startswith(root+"-relighted-"))]:
                scene = str(PurePosixPath(candidate).parent)
                other = json.loads(z.read(candidate))
                frames = other["frames"]
                if len(frames) != len(names) or {f["file_name"] for f in frames} != set(names):
                    raise ValueError(f"Unpaired camera identities for {scene}")
                pose_delta = max(float(np.abs(np.asarray(f["transform_matrix"])-reference[f["file_name"]]).max()) for f in frames)
                k_delta = max(abs(other[k]-dataset[k]) for k in ("fx", "fy", "cx", "cy"))
                if pose_delta > 1e-6 or k_delta > 1e-4:
                    raise ValueError(f"Unregistered light {scene}: {pose_delta}, {k_delta}")
                headers = []
                for name in names:
                    with z.open(f"{scene}/Radiance-exr/{name}.exr") as image:
                        header = exr_header(image)
                    if candidate == source:
                        original_headers[name] = header
                    elif header != original_headers[name]:
                        raise ValueError(f"Image calibration or encoding differs at {scene}/{name}")
                    if header not in headers:
                        headers.append(header)
                lights[scene] = {"pose_max_abs": pose_delta, "intrinsics_max_abs": k_delta,
                                 "camera_count": len(frames), "radiance_headers": headers,
                                 "transforms_sha256": hashlib.sha256(z.read(candidate)).hexdigest()}
            record = {"scene": root, "archive_sha256": archive_hash, "splits": splits, "lights": lights,
                      "representatives": [splits["test"][0], splits["test"][len(splits["test"])//2]],
                      "material_gt": False, "registered_relight": len(lights)>1,
                      "split_rule": "original manifest index mod 8: test=0, dev=4, remainder=train"}
            target = output / (PurePosixPath(root).name + ".json")
            target.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            print(root, {k:len(v) for k,v in splits.items()}, list(lights))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archives", nargs="+", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for archive in args.archives:
        audit(archive, args.out)
