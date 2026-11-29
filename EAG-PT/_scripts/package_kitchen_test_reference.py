"""Package and verify the Kitchen test split using Python with OpenImageIO and NumPy.

Build with --dataset TRAINING_ROOT --renders REPLAY_ROOT [OTHER_ROOT ...]
--output NEW_DIRECTORY. Render all 50 relit views using render_kitchen_source_pair.py
with --test-split --states relit, and original views 40 120 128 240 320 for replay checks.
Run --verify DIRECTORY to validate a distributed copy independently of the source files.
"""

import argparse
import hashlib
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np
import OpenImageIO as oiio


CHANNELS = {"Image": ("R", "G", "B"), "Depth": ("V",), "Normal": ("X", "Y", "Z"), "Emit": ("R", "G", "B")}
WITNESSES = (40, 120, 128, 240, 320)
# This tolerance identifies the Kitchen export used to build this benchmark.
REPLAY_RGB_MAE_MAX = 0.001
BASE_LIGHTS_HIDDEN = {"window-light": False, "inserted-sphere": True, "window-light.not-emissive": True}
RELIT_LIGHTS_HIDDEN = {**BASE_LIGHTS_HIDDEN, "window-light": True, "inserted-sphere": False}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_exr(path, kind):
    handle = oiio.ImageInput.open(str(path))
    if not handle:
        raise ValueError(f"Cannot read {path}: {oiio.geterror()}")
    try:
        spec = handle.spec()
        if (spec.width, spec.height, tuple(spec.channelnames)) != (540, 360, CHANNELS[kind]):
            raise ValueError(f"Unexpected EXR shape or channels in {path}")
        if spec.format.basetype != oiio.FLOAT:
            raise ValueError(f"Expected a 32-bit floating-point EXR in {path}, got {spec.format}")
        image = handle.read_image(format=oiio.FLOAT)
        if image is None or not np.isfinite(image).all():
            raise ValueError(f"Missing or nonfinite EXR data in {path}")
        return image
    finally:
        handle.close()


def verify(root):
    manifest = read_json(root / "manifest.json")
    cameras = read_json(root / "original/transforms.json")
    indices = list(range(0, 400, 8))
    if cameras != read_json(root / "relit/transforms.json") or manifest["test_indices"] != indices:
        raise ValueError("The two releases must share the original 50 test poses")
    if manifest["relit_render_settings"]["hidden_from_render"] != RELIT_LIGHTS_HIDDEN:
        raise ValueError("Incorrect relit emitter visibility")
    if manifest["original_replay_hidden_from_render"] != BASE_LIGHTS_HIDDEN:
        raise ValueError("Incorrect original replay emitter visibility")
    witnesses = read_json(root / "replay_validation.json")
    if set(witnesses) != {str(i) for i in WITNESSES}:
        raise ValueError("Original replay witnesses are incomplete")
    for index, evidence in witnesses.items():
        verify_witness(index, evidence)
    if len(cameras["frames"]) != len(indices):
        raise ValueError("Unexpected number of camera poses")
    expected = set()
    for frame, i in zip(cameras["frames"], indices):
        stem = frame["file_name"]
        if stem != f"{i:04d}-0045" or np.shape(frame["transform_matrix"]) != (4, 4):
            raise ValueError(f"Invalid test camera {i}")
        for state in ("original", "relit"):
            for kind in CHANNELS:
                rel = f"{state}/{kind}/{stem}.exr"
                expected.add(rel)
                read_exr(root / rel, kind)
                if sha256(root / rel) != manifest["exr_sha256"].get(rel):
                    raise ValueError(f"Digest mismatch for {rel}")
    if expected != set(manifest["exr_sha256"]):
        raise ValueError("Manifest contains unexpected EXRs")
    if expected != {p.relative_to(root).as_posix() for p in root.rglob("*.exr")}:
        raise ValueError("Unexpected image files outside of the manifest")
    for rel, digest in manifest["metadata_sha256"].items():
        if sha256(root / rel) != digest:
            raise ValueError(f"Metadata digest mismatch for {rel}")
    return len(expected)


def find_render(roots, state, stem):
    files = [root / state / (stem + ".json") for root in roots]
    matches = [f for f in files if f.is_file()]
    if len(matches) != 1:
        raise ValueError(f"Expected one {state} render for {stem}, found {matches}")
    path, = matches
    return path.parent, read_json(path)


def verify_witness(index, evidence):
    mae = evidence["linear_mae_by_pass"]["Image"]
    if not 0 <= mae <= REPLAY_RGB_MAE_MAX or evidence["depth_hit_disagreements"] != 0:
        raise ValueError(f"Kitchen replay mismatch for camera {index}: {evidence}")


def validate_replays(dataset, roots):
    result = {}
    for i in WITNESSES:
        stem = f"{i:04d}-0045"
        root, receipt = find_render(roots, "original", stem)
        delta = {}
        evidence = {}
        for kind in CHANNELS:
            rel = f"{kind}/{stem}.exr"
            if sha256(root / rel) != receipt["outputs"][rel]:
                raise ValueError(f"Original replay digest mismatch for {root / rel}")
            a, b = (read_exr(path / rel, kind) for path in (root, dataset))
            if kind == "Depth":
                hit_a = (a > 0) & (a < 1.e8)
                hit_b = (b > 0) & (b < 1.e8)
                evidence["depth_hit_disagreements"] = int(np.count_nonzero(hit_a != hit_b))
                if not (hit_a & hit_b).any():
                    raise ValueError(f"No shared visible surfaces in camera {i}")
                a, b = a[hit_a & hit_b], b[hit_a & hit_b]
            if kind == "Image":
                squared = (np.clip(a, 0, 1) - np.clip(b, 0, 1)) ** 2
                mse = float(squared.mean(dtype=np.float64))
                evidence["clipped_linear_rgb_psnr_db"] = -10 * np.log10(mse) if mse else None
            delta[kind] = float(np.mean(np.abs(a - b), dtype=np.float64))
        result[str(i)] = {"linear_mae_by_pass": delta, "replay_seconds": receipt["seconds"], **evidence}
        verify_witness(i, result[str(i)])
    return result


def build(dataset, roots, dst):
    source_cameras = read_json(dataset / "transforms.json")
    indices = list(range(0, len(source_cameras["frames"]), 8))
    if len(source_cameras["frames"]) != 400:
        raise ValueError("Expected 400 training-source cameras")
    relit_settings = [read_json(r / "relit/provenance.json") for r in roots if (r / "relit/provenance.json").is_file()]
    if not relit_settings:
        raise ValueError("No relit source with a render manifest")
    settings = relit_settings[0]
    if settings["cameras_sha256"] != sha256(dataset / "transforms.json"):
        raise ValueError("The source camera manifest differs from the rendered cameras")
    if any(other != settings for other in relit_settings):
        raise ValueError("Relit sources or render settings differ")
    if settings["hidden_from_render"] != RELIT_LIGHTS_HIDDEN:
        raise ValueError("Unexpected relit emitter visibility")
    original_settings = {**settings, "hidden_from_render": BASE_LIGHTS_HIDDEN}
    for r in roots:
        original_provenance = r / "original/provenance.json"
        if (r / "original").exists() and read_json(original_provenance) != original_settings:
            raise ValueError(f"Unexpected original replay settings in {r}")
    asset_files = [r / "source_assets.json" for r in roots if (r / "source_assets.json").is_file()]
    if not asset_files:
        raise ValueError("No source_assets.json from the Blender source replay")
    assets = read_json(asset_files[0])
    if assets["blend_sha256"] != settings["source_sha256"] or any(read_json(f) != assets for f in asset_files):
        raise ValueError("Inconsistent Blender source assets")

    release_cameras = {**source_cameras, "frames": []}
    sha, seconds, emission_pixels = {}, {}, {}
    strengths = [node["strength"] for node in assets["emitters"]["inserted-sphere"]["emission_nodes"]]
    if len(strengths) != 1 or strengths[0] <= 0:
        raise ValueError("Expected one positive emission strength on the Kitchen sphere")
    emission_threshold = strengths[0] / 2
    render_cameras = {
        r / "relit": read_json(r / "relit/transforms.json") for r in roots if (r / "relit").exists()
    }
    for i in indices:
        stem = f"{i:04d}-0045"
        frame = source_cameras["frames"][i]
        if int(frame["file_name"].split("-")[0]) != i:
            raise ValueError(f"Unexpected source camera order for {i}")
        rendered, receipt = find_render(roots, "relit", stem)
        if receipt["index"] != i:
            raise ValueError(f"Unexpected render camera index for {stem}")
        target_camera = {**frame, "file_name": stem}
        camera = render_cameras[rendered]
        if camera["frames"][i] != target_camera or any(camera[key] != source_cameras[key] for key in ("fx", "fy", "cx", "cy")):
            raise ValueError(f"Pose or intrinsics mismatch for camera {i}")
        release_cameras["frames"].append(target_camera)
        for state, src in (("original", dataset), ("relit", rendered)):
            for kind in CHANNELS:
                rel = f"{kind}/{stem}.exr"
                output = dst / state / rel
                output.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src / rel, output)
                digest = sha256(src / rel)
                if state == "relit" and digest != receipt["outputs"][rel]:
                    raise ValueError(f"Render digest mismatch: {src / rel}")
                sha[f"{state}/{rel}"] = digest
        seconds[str(i)] = receipt["seconds"]
        emit = read_exr(dst / "relit" / "Emit" / (stem + ".exr"), "Emit")
        emission_pixels[str(i)] = int(np.count_nonzero(emit.max(axis=-1) > emission_threshold))
    for state in ("original", "relit"):
        write_json(dst / state / "transforms.json", release_cameras)
    write_json(dst / "source_assets.json", assets)
    write_json(dst / "replay_validation.json", validate_replays(dataset, roots))
    write_json(dst / "manifest.json", {
        "test_indices": indices, "original_training_source": str(dataset.resolve()),
        "resolution": [540, 360], "exr_channels": CHANNELS, "relit_render_settings": settings,
        "original_replay_hidden_from_render": BASE_LIGHTS_HIDDEN,
        "replay_check": {
            "scope": "Source-version check for this Kitchen export and its five original-light replays",
            "max_full_frame_linear_rgb_mae": REPLAY_RGB_MAE_MAX, "max_depth_hit_disagreements": 0,
        },
        "camera_selection": "Indices 0, 8, ..., 392 of the 400-camera training-source manifest",
        "render_seconds": seconds, "total_relit_render_seconds": sum(seconds.values()),
        "relit_emission_pixels": {"threshold_max_rgb": emission_threshold, "by_frame": emission_pixels},
        "exr_sha256": sha,
        "metadata_sha256": {p: sha256(dst / p) for p in (
            "original/transforms.json", "relit/transforms.json", "source_assets.json", "replay_validation.json"
        )},
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", type=Path)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--renders", nargs="+", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.verify:
        print(f"Verified {verify(args.verify)} EXRs in {args.verify}")
        return
    if not args.dataset or not args.renders or not args.output:
        parser.error("Building a release requires --dataset, --renders and --output")
    out = args.output.resolve()
    if out.exists():
        parser.error(f"Output exists: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent, prefix="kitchen-test-build-") as temp:
        dst = Path(temp) / out.name
        dst.mkdir()
        build(args.dataset, args.renders, dst)
        count = verify(dst)
        dst.rename(out)
    print(f"Published {count} verified EXRs in {out}")


if __name__ == "__main__":
    main()
