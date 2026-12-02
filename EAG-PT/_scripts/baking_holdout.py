"""Freeze 50 unseen poses using source geometry only. Run inside Blender 4.2."""
import argparse
import json
import math
from pathlib import Path
import random
import sys

import bpy
from mathutils import Matrix

sys.path.insert(0, str(Path(__file__).resolve().parent))
from render_kitchen_source_pair import sha256, write_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-cameras", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261202)
    parser.add_argument("--fraction", type=float, default=.5)
    parser.add_argument("--exclude", type=Path, help="Previously sealed poses")
    parser.add_argument("--min-distance", type=float, default=.001)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
    original = json.loads(args.source_cameras.read_text(encoding="utf-8"))
    frames = original["frames"]
    if len(frames) != 400:
        raise ValueError("Expected all 400 registered cameras")
    poses = [Matrix(f["transform_matrix"]) for f in frames]
    centers = [p.translation for p in poses]
    center = sum(centers[1:], centers[0].copy()) / len(centers)
    yaw = sorted(range(len(poses)), key=lambda i: math.atan2(
        centers[i].y - center.y, centers[i].x - center.x))
    if not 0 < args.fraction < 1 or args.min_distance <= 0:
        raise ValueError("Invalid interpolation or distance")
    excluded = []
    if args.exclude:
        prior = json.loads(args.exclude.read_text())
        if len(prior["frames"]) != 50:
            raise ValueError("Expected 50 previously sealed poses")
        excluded = [Matrix(f["transform_matrix"]).translation for f in prior["frames"]]
    seed = args.seed
    rng = random.Random(seed)
    graph = bpy.context.evaluated_depsgraph_get()
    scene = bpy.context.scene
    result, pairs, occupied = [], [], []
    for index in range(50):
        anchors = yaw[index*8:index*8+8]
        rng.shuffle(anchors)
        accepted = False
        for i in anchors:
            neighbors = sorted((j for j in yaw if j != i), key=lambda j: (centers[i]-centers[j]).length)
            for j in neighbors:
                delta = centers[j] - centers[i]
                if delta.length < .001 or poses[i].to_quaternion().rotation_difference(
                        poses[j].to_quaternion()).angle > math.radians(35):
                    continue
                if scene.ray_cast(graph, centers[i], delta.normalized(), distance=delta.length)[0]:
                    continue
                pose = poses[i].lerp(poses[j], args.fraction)
                if min((pose.translation-other).length for other in centers+excluded+occupied) < args.min_distance:
                    continue
                occupied.append(pose.translation)
                name = f"{index:04d}-{scene.frame_current:04d}"
                result.append(dict(file_name=name, transform_matrix=[list(row) for row in pose]))
                pairs.append([frames[i]["file_name"], frames[j]["file_name"]])
                accepted = True
                break
            if accepted:
                break
        if not accepted:
            raise ValueError(f"No valid interpolated pose in azimuth stratum {index}")
    args.out.mkdir(parents=True, exist_ok=True)
    cameras = {k: original[k] for k in ("fx", "fy", "cx", "cy")}
    write_config(args.out/"transforms.json", dict(**cameras, frames=result))
    write_config(args.out/"pose-lock.json", dict(seed=seed, pairs=pairs, strata=50, fraction=args.fraction,
        excluded_sha256=sha256(args.exclude) if args.exclude else None, min_distance=args.min_distance,
        original_sha256=sha256(args.source_cameras), blend_sha256=sha256(Path(bpy.data.filepath)),
        poses_sha256=sha256(args.out/"transforms.json"), frame=scene.frame_current))


if __name__ == "__main__":
    main()
