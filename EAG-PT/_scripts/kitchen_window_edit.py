"""Fit the original Kitchen window plane and mask unsupported Gaussians using training AOVs."""
import argparse
from pathlib import Path

import numpy as np
from plyfile import PlyData

from _scripts.diagnose_kitchen_relighting import Inputs, hit, manifest
from _scripts.kitchen_render_comparison import save, sha256


EMIT_CORE = 0.99 * 16.032
FRONT_ALLOWANCE = 0.30  # world units around the window plane
SURFACE_TOLERANCE = 0.02
MIN_WINDOW_VIEWS = 3


def load_aovs(inputs, dataset, name):
    emit = inputs.exr(dataset / "Emit" / (name + ".exr"), "emitter")
    depth = inputs.exr(dataset / "Depth" / (name + ".exr"), "scalar")
    return emit, depth


def fit_plane(inputs, dataset, optics, frames):
    points = []
    origins = []
    for frame in frames:
        pose = np.asarray(frame["transform_matrix"])
        emit, depth = load_aovs(inputs, dataset, frame["file_name"])
        y, x = np.where((emit >= EMIT_CORE) & hit(depth))
        if not len(y):
            continue
        i = np.linspace(0, len(y) - 1, min(256, len(y)), dtype=int)
        y, x = y[i], x[i]
        rays = np.column_stack(((x + .5 - optics["cx"]) / optics["fx"],
                                -(y + .5 - optics["cy"]) / optics["fy"], -np.ones(len(x))))
        points.append((rays * depth[y, x, None]) @ pose[:3, :3].T + pose[:3, 3])
        origins.append(pose[:3, 3])
    if len(points) < MIN_WINDOW_VIEWS:
        raise ValueError("Insufficient independent training views of the original window.")
    pts = np.concatenate(points)
    keep = np.ones(len(pts), dtype=bool)
    for _ in range(4):
        center = pts[keep].mean(axis=0)
        _, _, vt = np.linalg.svd(pts[keep] - center, full_matrices=False)
        normal = vt[-1]
        residual = np.abs((pts - center) @ normal)
        keep = residual <= max(.005, 4 * np.median(residual))
    if np.dot(np.mean(origins, axis=0) - center, normal) > 0:
        normal = -normal  # positive points behind the window as viewed from the room
    if np.quantile(residual, .90) > .02:
        raise ValueError(f"Original training depth is inconsistent with one window plane: {np.quantile(residual, .90)}")
    return center, normal, dict(n_views=len(origins), points=len(pts), inliers=int(keep.sum()),
                                residual_q50_q90_q99=np.quantile(residual, [.5, .9, .99]).tolist())


def vote(inputs, dataset, optics, frames, xyz, center, normal):
    plane_distance = (xyz - center) @ normal
    eligible = np.flatnonzero(plane_distance >= -FRONT_ALLOWANCE)
    window = np.zeros(len(xyz), dtype=np.int32)
    surface = np.zeros_like(window)
    for frame in frames:
        emit, depth = load_aovs(inputs, dataset, frame["file_name"])
        pose = np.asarray(frame["transform_matrix"])
        cam = (xyz[eligible] - pose[:3, 3]) @ pose[:3, :3]
        z = -cam[:, 2]
        visible = np.flatnonzero(z > .2)
        u = np.floor(optics["cx"] + optics["fx"] * cam[visible, 0] / z[visible]).astype(int)
        v = np.floor(optics["cy"] - optics["fy"] * cam[visible, 1] / z[visible]).astype(int)
        inside = (u >= 0) & (u < depth.shape[1]) & (v >= 0) & (v < depth.shape[0])
        u, v, i = u[inside], v[inside], visible[inside]
        e, d, delta = emit[v, u], depth[v, u], z[i] - depth[v, u]
        window[eligible[i[(e >= EMIT_CORE) & hit(d) & (delta >= -FRONT_ALLOWANCE)]]] += 1
        surface[eligible[i[(e <= 1e-6) & hit(d) & (np.abs(delta) <= SURFACE_TOLERANCE)]]] += 1
    return window, surface, plane_distance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True, help="Original-light 400-camera Kitchen dataset")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    inputs = Inputs()
    optics = manifest(inputs, args.dataset)
    if len(optics["frames"]) != 400:
        raise ValueError("Expected the original 400-camera Kitchen dataset.")
    frames = [frame for i, frame in enumerate(optics["frames"]) if i % 8]
    center, normal, fit = fit_plane(inputs, args.dataset, optics, frames)
    ply = PlyData.read(args.checkpoint, mmap=False)
    points = ply["vertex"].data
    xyz = np.column_stack([points[k] for k in ("x", "y", "z")])
    window, surface, distances = vote(inputs, args.dataset, optics, frames, xyz, center, normal)
    source = sha256(args.checkpoint)
    ids = np.flatnonzero((window >= MIN_WINDOW_VIEWS) & (surface == 0) &
                         (points["opacities"] > 0) & (points["emissives"] <= .1))
    args.output.mkdir(parents=True, exist_ok=False)
    path = args.output / "window-edit.ply"
    np.savez_compressed(args.output / "window-edit.npz", ids=ids, source_opacity=points["opacities"][ids],
                        window_votes=window, protected_surface_votes=surface, signed_plane_distance=distances)
    points["opacities"][ids] = 0
    ply.write(path)
    restored = PlyData.read(path)["vertex"].data
    before = PlyData.read(args.checkpoint)["vertex"].data
    for field in before.dtype.names:
        if field == "opacities":
            np.testing.assert_array_equal(np.flatnonzero(before[field] != restored[field]), ids)
        else:
            np.testing.assert_array_equal(restored[field], before[field])
    save(args.output / "window-edit.json", dict(checkpoint=str(args.checkpoint), source_sha256=source,
         output_ply=str(path), output_sha256=sha256(path), total_gaussians=len(points), selected=len(ids),
         selected_distance_quantiles=np.quantile(distances[ids], [0, .25, .5, .75, 1]).tolist() if len(ids) else [],
         protected_by_depth=int(((window >= MIN_WINDOW_VIEWS) & (surface > 0)).sum()),
         center=center.tolist(), outward_normal=normal.tolist(), fit=fit,
         selection=dict(emit_core=EMIT_CORE, front_allowance=FRONT_ALLOWANCE,
                        surface_depth_tolerance=SURFACE_TOLERANCE, min_window_views=MIN_WINDOW_VIEWS),
         training_frame_names=[f["file_name"] for f in frames], input_sha256=inputs.hashes))
    print(f"Window edit: {len(ids)} / {len(points)} Gaussians. Output: {path}", flush=True)


if __name__ == "__main__":
    main()
