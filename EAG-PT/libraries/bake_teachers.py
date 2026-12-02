"""Camera and model provenance shared by the A8 teacher and radiance baker."""

import hashlib
import json
from pathlib import Path
import re


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def camera_record(camera):
    return {
        "name": camera.name,
        "size": [int(camera.image_width), int(camera.image_height)],
        "intrinsics": [float(getattr(camera, k)) for k in ("focal_x", "focal_y", "center_x", "center_y")],
        "rotation": camera.camera_R.tolist(),
        "translation": camera.camera_t.tolist(),
    }


def record_teacher(camera, path):
    return {**camera_record(camera), "file": path.name, "sha256": digest(path)}


def write_manifest(folder, records, edited, spp, bounce, scenario, *, split="train"):
    if not records or len({r["file"] for r in records}) != len(records):
        raise ValueError("Duplicate or empty teacher output")
    manifest = {
        "version": 1, "split": split, "edited_ply_sha256": digest(edited),
        "spp": spp, "bounces": bounce, "scenario": scenario, "cameras": records,
    }
    target = Path(folder) / "teachers.json"
    staged = target.with_suffix(".tmp")
    staged.write_text(json.dumps(manifest, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    staged.replace(target)


def teacher_paths(folder, cameras, edited, *, require_manifest, split="train", allow_subset=False):
    folder = Path(folder)
    manifest_path = folder / "teachers.json"
    if not manifest_path.exists():
        if require_manifest:
            raise FileNotFoundError(manifest_path)
        # Some archived renderers emit the camera stem, others the training-list index.
        stems = {}
        for path in folder.glob("*denoised*.exr"):
            match = re.fullmatch(r"(.+)_spp\d+_radiance_duration.*_denoised.*\.exr", path.name)
            if not match or match[1] in stems:
                raise ValueError(f"Ambiguous legacy teacher file: {path}")
            stems[match[1]] = path
        names = [c.name.replace("\\","/").rsplit("/",1)[-1] for c in cameras]
        if len(set(names)) == len(names) and set(stems) == set(names):
            return [stems[name] for name in names]
        positions = [f"camera{i}" for i in range(len(cameras))]
        if set(stems) != set(positions):
            raise ValueError("Incomplete legacy training-camera indices")
        return [stems[name] for name in positions]
    doc = json.loads(manifest_path.read_text(encoding="utf-8"))
    if doc["version"] != 1 or doc["split"] != split or doc["edited_ply_sha256"] != digest(edited):
        raise ValueError("Teacher manifest has an incompatible version, split or model hash")
    records = doc["cameras"]
    by_name = {entry["name"]: entry for entry in records}
    requested = {c.name for c in cameras}
    if (len(by_name) != len(records) or len({r["file"] for r in records}) != len(records)
            or len(requested) != len(cameras) or not requested <= by_name.keys()
            or (not allow_subset and len(cameras) != len(records))):
        raise ValueError("Teacher and training-camera identities differ")
    paths = []
    for camera in cameras:
        record = by_name[camera.name]
        path = (folder / record["file"]).resolve()
        if path.parent != folder.resolve() or path.suffix.lower() != ".exr":
            raise ValueError(f"Invalid teacher path for {camera.name}")
        if any(record.get(k) != value for k, value in camera_record(camera).items()):
            raise ValueError(f"Teacher camera calibration differs for {camera.name}")
        if digest(path) != record["sha256"]:
            raise ValueError(f"Teacher image hash differs for {camera.name}")
        paths.append(path)
    return paths
