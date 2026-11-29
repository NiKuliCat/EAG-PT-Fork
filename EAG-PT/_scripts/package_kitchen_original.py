"""Publish a loader-ready original-light Kitchen dataset after resolving actual EXR stems.

    python -m _scripts.package_kitchen_original --dataset OLD_EXPORT --output NEW_DIRECTORY
    python -m _scripts.package_kitchen_original --verify NEW_DIRECTORY
"""

import argparse
import hashlib
import json
import re
import shutil
import tempfile
from pathlib import Path

import numpy as np

from _scripts.package_kitchen_test_reference import read_exr, read_json, sha256


# read_exr validates 540 x 360, float32, named channels, and finite samples.
AOV_LAYOUT = {
    "BaseColor": "Image", "Depth": "Depth", "Emit": "Emit", "Image": "Image",
    "Metallic": "Depth", "Normal": "Normal", "Roughness": "Depth",
}
ASSETS = ("points3d.ply", "material_manifest.json")
CAMERAS = 400


def write_json(path, obj):
    path.write_bytes((json.dumps(obj, indent=2, allow_nan=False) + "\n").encode("utf-8"))


def scan_stems(root):
    ids = set(range(CAMERAS))
    names = None
    for aov in AOV_LAYOUT:
        current = {}
        for path in (root / aov).glob("*.exr"):
            match = re.fullmatch(r"(\d{4})-(\d{4})", path.stem, flags=re.ASCII)
            if not match:
                raise ValueError(f"Unexpected EXR stem: {path}")
            index = int(match[1])
            if index in current:
                raise ValueError(f"Multiple images for camera {index} in {aov}")
            current[index] = path.stem
        if set(current) != ids:
            raise ValueError(f"Incomplete or unexpected camera IDs in {root / aov}")
        if names is not None and current != names:
            raise ValueError(f"Inconsistent frame suffixes in {root / aov}")
        names = current
    return names


def align_manifest(cameras, stems):
    frames = cameras["frames"]
    intrinsics = [cameras[key] for key in ("fx", "fy", "cx", "cy")]
    if not np.isfinite(intrinsics).all() or min(intrinsics[:2]) <= 0:
        raise ValueError("Invalid camera intrinsics")
    if len(frames) != CAMERAS:
        raise ValueError(f"Expected {CAMERAS} cameras")
    seen = set()
    aligned = []
    for index, frame in enumerate(frames):
        match = re.fullmatch(r"(\d{4})-\d{4}", frame["file_name"], flags=re.ASCII)
        if not match or int(match[1]) != index:
            raise ValueError(f"Camera {index} has an unexpected ID or order")
        matrix = np.asarray(frame["transform_matrix"], dtype=np.float64)
        if matrix.shape != (4, 4) or not np.isfinite(matrix).all() or not np.allclose(matrix[3], [0, 0, 0, 1]):
            raise ValueError(f"Invalid camera transform at {index}")
        R = matrix[:3, :3]
        if not np.allclose(R.T @ R, np.eye(3), rtol=0, atol=1.e-5) or not np.isclose(np.linalg.det(R), 1, atol=1.e-5):
            raise ValueError(f"Invalid rotation at camera {index}")
        fingerprint = tuple(matrix.ravel())
        if fingerprint in seen:
            raise ValueError(f"Duplicate pose for camera {index}")
        seen.add(fingerprint)
        aligned.append({**frame, "file_name": stems[index]})
    return {**cameras, "frames": aligned}


def content_fingerprint(digests):
    listing = "".join(f"{digests[name]}  {name}\n" for name in sorted(digests))
    return hashlib.sha256(listing.encode("ascii")).hexdigest()


def structural_fingerprint(obj):
    canonical = json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def split(stems):
    return {
        "train": [stems[i] for i in range(CAMERAS) if i % 8],
        "test": [stems[i] for i in range(0, CAMERAS, 8)],
    }


def verify(root, source=None):
    report = read_json(root / "dataset-release.json")
    stems = scan_stems(root)
    cameras = read_json(root / "transforms.json")
    if align_manifest(cameras, stems) != cameras or structural_fingerprint(cameras) != report["camera_object_sha256"]:
        raise ValueError("Camera manifest does not match the EXR filenames or recorded camera object")
    if source is not None:
        old = read_json(source / "transforms.json")
        if cameras != align_manifest(old, scan_stems(source)) or sha256(source / "transforms.json") != report["source_camera_sha256"]:
            raise ValueError("Published camera poses, order or intrinsics differ from source")
    if split(stems) != report["split"]:
        raise ValueError("Train/test split differs from the loader's every-eighth-camera rule")
    files = {f"{aov}/{stem}.exr" for aov in AOV_LAYOUT for stem in stems.values()}
    if files != set(report["exr_sha256"]) or files != {p.relative_to(root).as_posix() for p in root.rglob("*.exr")}:
        raise ValueError("EXR inventory differs from release manifest")
    for name in sorted(files):
        path = root / name
        read_exr(path, AOV_LAYOUT[name.split("/")[0]])
        if sha256(path) != report["exr_sha256"][name]:
            raise ValueError(f"Published EXR digest differs from the source digest: {name}")
        if source is not None and sha256(source / name) != report["exr_sha256"][name]:
            raise ValueError(f"Source EXR has changed: {name}")
    if content_fingerprint(report["exr_sha256"]) != report["exr_tree_sha256"]:
        raise ValueError("EXR collection fingerprint mismatch")
    if set(report["metadata_sha256"]) != {*ASSETS, "transforms.json"}:
        raise ValueError("Missing release metadata")
    for name, digest in report["metadata_sha256"].items():
        if digest != sha256(root / name):
            raise ValueError(f"Metadata digest differs: {name}")
        if source is not None and name in ASSETS and digest != sha256(source / name):
            raise ValueError(f"Source asset has changed: {name}")
    print(f'Verified {len(files)} EXRs, 350 train / 50 test, EXR SHA-256 {report["exr_tree_sha256"]}', flush=True)


def build(source, output):
    source, output = source.resolve(), output.resolve()
    if output.exists() or output.is_relative_to(source):
        raise ValueError(f"Choose a new output directory outside the source: {output}")
    stems = scan_stems(source)
    old = read_json(source / "transforms.json")
    cameras = align_manifest(old, stems)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix="kitchen-original-build-") as staging:
        dst = Path(staging) / output.name
        dst.mkdir()
        digests = {}
        for aov in AOV_LAYOUT:
            (dst / aov).mkdir()
            for stem in stems.values():
                name = f"{aov}/{stem}.exr"
                digests[name] = sha256(source / name)
                shutil.copyfile(source / name, dst / name)
        for name in ASSETS:
            shutil.copyfile(source / name, dst / name)
        write_json(dst / "transforms.json", cameras)
        metadata = {name: sha256(source / name) for name in ASSETS}
        metadata["transforms.json"] = sha256(dst / "transforms.json")
        write_json(dst / "dataset-release.json", {
            "source_camera_sha256": sha256(source / "transforms.json"),
            "camera_object_sha256": structural_fingerprint(cameras),
            "renamed_camera_entries": sum(x["file_name"] != y["file_name"] for x, y in zip(old["frames"], cameras["frames"])),
            "split": split(stems), "metadata_sha256": metadata,
            "exr_sha256": dict(sorted(digests.items())), "exr_tree_sha256": content_fingerprint(digests),
        })
        verify(dst, source)
        dst.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args()
    if args.verify and not args.output:
        verify(args.verify, args.dataset)
    elif args.dataset and args.output and not args.verify:
        build(args.dataset, args.output)
    else:
        parser.error("Supply --dataset with --output to publish, or use --verify [--dataset SOURCE]")


if __name__ == "__main__":
    main()
