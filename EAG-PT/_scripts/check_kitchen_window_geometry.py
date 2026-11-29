"""Independently check Kitchen window clipping against original-light training rays and the source mesh."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


def digest(p):
    with p.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write(p, data):
    with p.open("x", encoding="utf8") as handle:
        json.dump(data, handle, allow_nan=False, indent=2)
        handle.write("\n")


def sample(args):
    from _scripts.kitchen_window_edit import Inputs, EMIT_CORE, hit, load_aovs, manifest

    inputs = Inputs()
    optics = manifest(inputs, args.dataset)
    if len(optics["frames"]) != 400 or args.output.exists():
        raise ValueError("Expected 400 cameras and a fresh output path.")
    rng = np.random.default_rng(2026)
    rows = []
    for i, frame in enumerate(optics["frames"]):
        if i % 8 == 0:
            continue
        emit, depth = load_aovs(inputs, args.dataset, frame["file_name"])
        y, x = np.where((emit >= EMIT_CORE) & hit(depth))
        if len(y) < 16:
            continue
        samples = np.sort(rng.choice(len(y), 8, replace=False))
        y, x = y[samples], x[samples]
        pose = np.asarray(frame["transform_matrix"])
        rays = np.stack(((x + .5 - optics["cx"]) / optics["fx"],
                         -(y + .5 - optics["cy"]) / optics["fy"], -np.ones(len(x))), axis=1) @ pose[:3, :3].T
        norm = np.linalg.norm(rays, axis=1)
        rows.append(np.column_stack((np.repeat(i, len(x)), x, y, np.tile(pose[:3, 3], (len(x), 1)),
                                     rays / norm[:, None], depth[y, x] * norm)))
    np.savez_compressed(args.output, rays=np.concatenate(rows))


def replay(args):
    from plyfile import PlyData
    from scipy.spatial.transform import Rotation
    from _scripts.trace_kitchen_window import QuadHits, composite
    from libraries.kitchen_relighting import WINDOW_APERTURE

    p = PlyData.read(args.checkpoint)["vertex"].data
    def columns(keys):
        return np.column_stack([p[k] for k in keys])
    xyz = columns("xyz")
    quat = columns([f"quaternions_{j}" for j in (1, 2, 3, 0)])
    rotations = Rotation.from_quat(quat).as_matrix()
    coords = 3 * np.array([[-1, -1], [1, -1], [-1, 1], [1, 1]], dtype=np.float32)
    scaled = columns(["scales_0", "scales_1"])[:, None, :] * coords[None, :, :]
    verts = xyz[:, None, :] + np.einsum("nki,nji->nkj", scaled, rotations[:, :, :2])
    quads = QuadHits(verts.astype(np.float32))
    opacity = p["opacities"].copy()
    opacity[p["emissives"] > .1] = 0
    plane, xmin, xmax, zmin, zmax, eps = WINDOW_APERTURE
    records, coverage, posterior = [], [], []
    ids = Counter()
    crossing = 0
    rays = np.load(args.rays)["rays"]
    physical_points = {}
    if args.mesh is not None:
        mesh_result = json.loads(args.mesh.read_text(encoding="utf8"))
        physical_points = {(p["frame"], p["x"], p["y"]): np.array(p["position"])
                           for p in mesh_result["physical_hits_after_removal"]}
    surviving_surfaces = []
    for row in rays:
        origin, direction = row[3:6], row[6:9]
        quads.at_origin(origin)
        hits = quads.intersect(direction)
        t = (plane - origin[1]) / direction[1]
        x, _, z = origin + direction * t
        within = (direction[1] > 0 and origin[1] < plane - eps and
                  xmin + eps < x < xmax - eps and zmin + eps < z < zmax - eps)
        crossing += bool(within)
        i = hits[:, 1].astype(int)
        clip = (within & (origin[1] + hits[:, 0] * direction[1] > plane + eps) &
                (xyz[i, 1] < plane - eps) & (p["emissives"][i] <= .1))
        base = composite(hits, opacity)
        result = composite(hits[~clip], opacity)
        key = tuple(int(k) for k in row[:3])
        if key in physical_points:
            distance = np.linalg.norm(physical_points[key] - origin)
            def surface_weight(rows):
                return sum(w for _, t, _, _, w in rows if abs(t - distance) <= .02)
            surviving_surfaces.append(dict(frame=key[0], x=key[1], y=key[2],
                  reference_distance=distance, coverage_before=sum(k[-1] for k in base),
                  coverage_after=sum(k[-1] for k in result), weight_within_2cm_before=surface_weight(base),
                  weight_within_2cm_after=surface_weight(result)))
        coverage.append(sum(k[-1] for k in base))
        posterior.append(sum(k[-1] for k in result))
        for i, dist, _, _, weight in base:
            ids[i] += weight
            records.append((weight, origin[1] + dist * direction[1] - plane, xyz[i, 1] - plane))
    a = np.array(records)
    idx = np.argsort(a[:, 1])
    weights = np.cumsum(a[idx, 0])
    share = a[(a[:, 2] >= -.3) & (a[:, 2] < -.02), 0].sum() / a[:, 0].sum()
    write(args.output, dict(ply_sha256=digest(args.checkpoint), sampled_rays=len(rays),
          train_views=len(np.unique(rays[:, 0])), rays_crossing_aperture=crossing,
          original_window_strength=16.032, random_seed=2026, window_aperture=list(WINDOW_APERTURE),
          geometry="scene source only; original emitters disabled; no inserted lightball",
          coverage_before=float(np.mean(coverage)), coverage_after=float(np.mean(posterior)),
          relative_coverage_reduction=float(1 - np.mean(posterior) / np.mean(coverage)),
          weighted_hit_y_minus_plane_q01_q10_q50_q90_q99=np.interp(
              np.array([.01, .1, .5, .9, .99]) * weights[-1], weights, a[idx, 1]).tolist(),
          weight_fraction_center_2_to_30cm_in_front=float(share),
          source_mesh_surfaces=surviving_surfaces,
          top_gaussians=[dict(id=i, fraction=w / weights[-1], center=xyz[i].tolist(),
                              scales=[float(p["scales_0"][i]), float(p["scales_1"][i])],
                              opacity=float(p["opacities"][i]), emissivity=float(p["emissives"][i]))
                         for i, w in ids.most_common(8)]))


def mesh(args):
    import bpy
    from mathutils import Vector

    scene = bpy.context.scene
    for obj in scene.objects:
        if obj.type == "MESH":
            obj.hide_viewport = obj.hide_render
    window = scene.objects["window-light"]
    points = [list(window.matrix_world @ v.co) for v in window.data.vertices]
    rays = np.load(args.rays)["rays"]
    def cast():
        bpy.context.view_layer.update()
        deps = bpy.context.evaluated_depsgraph_get()
        names, locations = [], []
        for row in rays:
            origin, direction = Vector(row[3:6]), Vector(row[6:9])
            ok, xyz, _, _, obj, _ = scene.ray_cast(deps, origin, direction)
            names.append(obj.name if ok else "__miss__")
            locations.append(list(xyz) if ok else None)
        return names, locations
    before, _ = cast()
    window.hide_viewport = True
    after, locations = cast()
    pairs = Counter(zip(before, after))
    write(args.output, dict(source_sha256=digest(Path(bpy.data.filepath)), samples=len(rays),
                            source_vertices=points, pairs=[dict(original=a, after_hiding_source=b, rays=n)
                            for (a, b), n in pairs.most_common()],
                            physical_hits_after_removal=[dict(frame=int(row[0]), x=int(row[1]), y=int(row[2]),
                                  object=name, position=point) for row, name, point in zip(rays, after, locations)
                                  if point is not None],
                            method="Blender scene.ray_cast on original training rays; triangle intersections ignore material transparency."))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("sample")
    a.add_argument("--dataset", required=True, type=Path)
    b = sub.add_parser("replay")
    b.add_argument("--checkpoint", required=True, type=Path)
    b.add_argument("--mesh", type=Path, help="Optional result of the mesh subcommand, for true exterior hits")
    c = sub.add_parser("mesh")
    for p in (b, c):
        p.add_argument("--rays", required=True, type=Path)
    for p in (a, b, c):
        p.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else None)
    {"sample": sample, "replay": replay, "mesh": mesh}[args.cmd](args)
