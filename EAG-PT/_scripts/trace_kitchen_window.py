"""Record scenario-100 primary hits and independently compare their weights with OptiX."""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy import ndimage

from _scripts.diagnose_kitchen_relighting import Inputs, hit, manifest
from _scripts.kitchen_render_comparison import save, sha256
from _scripts.kitchen_window_edit import EMIT_CORE, load_aovs


def dot_rows(a, b):
    return np.sum(a * b, axis=-1)


class QuadHits:
    """Use the very same triangles, barycentric UVs and hit ordering as devicePrograms.cu."""

    def __init__(self, vertices):
        self.v = np.asarray(vertices, dtype=np.float64).reshape(-1, 4, 3)
        self.c = self.v.mean(axis=1)
        self.r2 = np.max(np.sum((self.v - self.c[:, None, :]) ** 2, axis=2), axis=1)

    def at_origin(self, origin):
        self.origin = np.asarray(origin, dtype=np.float64)
        self.oc = self.c - self.origin
        self.oc2 = dot_rows(self.oc, self.oc)

    def intersect(self, direction):
        direction = direction.astype(np.float64)
        along = self.oc @ direction
        dir2 = np.dot(direction, direction)
        ids = np.flatnonzero(self.oc2 - along * along / dir2 <= self.r2 + 1e-8)
        captures = []
        for tri, flip in (((0, 1, 2), 1), ((3, 2, 1), -1)):
            a, b, c = (self.v[ids, i] for i in tri)
            ab, ac, ao = b - a, c - a, self.origin - a
            h = np.cross(direction, ac)
            det = dot_rows(ab, h)
            parallel = np.abs(det) < 1e-20
            denom = np.where(parallel, 1, det)
            q = np.cross(ao, ab)
            u, v = dot_rows(ao, h) / denom, (q @ direction) / denom
            dist = dot_rows(ac, q) / denom
            ok = ~parallel & (u >= 0) & (v >= 0) & (u + v <= 1) & (dist >= .2) & (dist < 999999.)
            captures.append(np.column_stack((dist[ok], ids[ok], flip * 3 * (2 * u[ok] - 1),
                                             flip * 3 * (2 * v[ok] - 1))))
        hits = np.concatenate(captures)
        return hits[np.argsort(hits[:, 0], kind="stable")]


def composite(hits, opacity):
    rows = []
    t = 1.
    j = 0
    while j < len(hits):
        chunk = hits[j:j + 16]
        for distance, idx, u, v in chunk:
            i = int(idx)
            alpha = float(opacity[i] * np.exp(-.5 * (u * u + v * v)))
            weight = t * alpha
            if weight < 1e-6:
                continue
            if t * (1 - alpha) < 1e-4:
                return rows
            rows.append((i, distance, t, alpha, weight))
            if len(rows) == 2333:
                return rows
            t *= 1 - alpha
        if len(chunk) < 16:
            return rows
        j = int(np.searchsorted(hits[:, 0], chunk[-1, 0] + 1e-5))
    return rows


def native_order_weights(intersections, accepted_ids, accepted_distances, opacity):
    rows = []
    trans = 1.
    for idx, distance in zip(accepted_ids, accepted_distances):
        i = int(idx)
        found = intersections[intersections[:, 1] == i]
        if not len(found):
            raise ValueError(f"Native surfel {i} at distance {distance} lacks a geometric triangle intersection")
        t, _, u, v = found[np.argmin(abs(found[:, 0] - distance))]
        alpha = float(opacity[i] * np.exp(-.5 * (u*u + v*v)))
        rows.append((i, t, trans, alpha, trans * alpha))
        trans *= 1 - alpha
    return rows


def reduce_hits(hits, tags, emissive):
    out = np.zeros(6)
    for i, dist, _, _, weight in hits:
        out[0] += weight
        out[1] += weight * dist
        out[2:5] += weight * tags[i]
        out[5] += weight * emissive[i]
    if out[0]:
        out[1] /= out[0]
    return out


def regions(emit, depth):
    window = emit > 1e-6
    core = ndimage.binary_erosion(emit >= EMIT_CORE, structure=np.ones((3, 3)), iterations=2)
    if window.any():
        near = ndimage.binary_dilation(window, structure=np.ones((3, 3)), iterations=8)
        wall = near & ~window & hit(depth)
    else:
        wall = hit(depth)
    return dict(window_core=core, window_fringe=window & ~core, surrounding_surface=wall)


def native(array):
    return array.detach().cpu().numpy()


def sample_region(mask, count, seed):
    indices = np.flatnonzero(mask)
    if len(indices) > count:
        indices = np.sort(np.random.default_rng(seed).choice(indices, count, replace=False))
    return np.unravel_index(indices, mask.shape)


def record_native(camera, tracer, model, pixels):
    import torch
    from libraries.classes import Differentiable_EAG_OptiX_nobounce

    stride = 2333  # MAXIMAL_HITCOUNT_ALONG_THE_RAY
    device = model.positions.device
    slots = np.full((camera.image_height, camera.image_width), -1, dtype=np.int32)
    for i, (y, x) in enumerate(pixels):
        slots[y, x] = i
    slot_buffer = torch.as_tensor(slots, device=device)
    ids = torch.full((len(pixels), stride), -1, dtype=torch.int32, device=device)
    distances = torch.zeros_like(ids, dtype=torch.float32)
    torch.cuda.synchronize()
    tracer.setPrimaryHitRecorder(slot_buffer.data_ptr(), ids.data_ptr(), distances.data_ptr(), stride)
    try:
        res, _ = Differentiable_EAG_OptiX_nobounce(camera, tracer, model)
        torch.cuda.synchronize()
    finally:
        tracer.setPrimaryHitRecorder(0, 0, 0, 0)
    ids, distances = native(ids), native(distances)
    return res, {pixel: (idx[idx >= 0], t[idx >= 0]) for pixel, idx, t in zip(pixels, ids, distances)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--edit-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--lightball", type=Path, default=Path(
        "_output/Blender-assets-lightball_0-radiant/iter30000-plys/optimized-2d-gaussians.ply"))
    parser.add_argument("--lightball-center", default="1,0,2.25")
    parser.add_argument("--frames", default="40,120,240,320,128")
    parser.add_argument("--samples-per-region", type=int, default=32)
    args = parser.parse_args()
    import torch
    import eag_pt_tracer_optix as optix
    from libraries.classes import EAGNvsDataset, EmissionAwareGaussians
    from libraries.configs import TracerConfig
    from libraries.kitchen_relighting import relight_kitchen
    from libraries.utilities import setup_torch_and_random

    setup_torch_and_random()
    source = EmissionAwareGaussians.LoadPly(args.checkpoint)
    ball = EmissionAwareGaussians.LoadPly(args.lightball)
    model = relight_kitchen(source, ball, args.lightball_center)
    edit_path = args.edit_dir / "window-edit.json"
    edit = json.loads(edit_path.read_text())
    if sha256(args.checkpoint) != edit["source_sha256"] or source.count != edit["total_gaussians"]:
        raise ValueError("Window edit and trace checkpoint disagree")
    with np.load(args.edit_dir / "window-edit.npz") as record:
        ids = record["ids"]
    plane, normal = np.array(edit["center"]), np.array(edit["outward_normal"])
    candidate = np.zeros(model.count, dtype=bool)
    candidate[ids] = True
    xyz = native(model.positions)
    signed_center = (xyz - plane) @ normal
    # Replacing the albedo by indicator channels leaves native depth, coverage and hit traversal unchanged.
    tags = np.column_stack((candidate, signed_center >= 0, np.abs(signed_center) <= .02)).astype(np.float32)
    model.albedos = torch.as_tensor(tags, device=model.positions.device)
    opacity = native(model.opacities).ravel()
    emissive = native(model.emissives).ravel()
    vertices, indices = model.get_triangles_vertices_and_indices_for_optix_build_acceleration_structure()
    vertices, indices = vertices.contiguous(), indices.contiguous()
    tracer = optix.SampleRenderer()
    tracer.buildAccel(vertices.shape[0], vertices.data_ptr(), indices.shape[0], indices.data_ptr())
    quads = QuadHits(native(vertices))
    inputs = Inputs()
    optics = manifest(inputs, args.dataset)
    frame_ids = [int(x) for x in args.frames.split(",")]
    frames = [f for f in optics["frames"] if int(f["file_name"].split("-")[0]) in frame_ids]
    if len(frames) != len(frame_ids) or args.samples_per_region <= 0:
        raise ValueError("Incomplete camera selection or invalid sample count.")
    config = TracerConfig(argparse.ArgumentParser())
    config.PBR_ENABLED = config.DATASET_IS_SYNTHETIC = True
    config.NVS_DATASET_PATH, config.DOWN_SAMPLE_SCALE_WHEN_LOADING_DATA = args.dataset, 1.
    cams = EAGNvsDataset.LoadBlenderTransformsJson(config, args.dataset / "transforms.json",
                                                  frame_names=[f["file_name"] for f in frames])
    args.output.mkdir(parents=True, exist_ok=False)
    summary = dict(checkpoint_sha256=edit["source_sha256"], lightball_sha256=sha256(args.lightball),
                   edit_manifest_sha256=sha256(edit_path), lightball_center=args.lightball_center,
                   map_channels=["coverage", "mean_ray_distance", "candidate_weight", "behind_center_weight",
                                 "center_within_2cm_weight", "emissivity_weight"], frames={})
    all_errors = []
    repeated_rays = 0
    extra_occurrences = 0
    sequence_matches = 0
    t_differences = []
    ordered_errors = []
    all_ids = {}
    with (args.output / "primary-hits.jsonl").open("x", encoding="utf-8") as log, torch.no_grad():
        for camera in cams:
            name = camera.name
            emit, depth = load_aovs(inputs, args.dataset, name)
            samples = {}
            for j, (key, mask) in enumerate(regions(emit, depth).items()):
                if mask.any():
                    sy, sx = sample_region(mask, args.samples_per_region, int(name.split("-")[0]) * 10 + j)
                    samples[key] = (mask, list(zip(sy.tolist(), sx.tolist())))
            pixels = [p for _, pts in samples.values() for p in pts]
            res, captured = record_native(camera, tracer, model, pixels)
            h, w = emit.shape
            maps = np.concatenate([native(res.buffer_alphas), native(res.buffer_distances),
                                   native(res.buffer_albedos), native(res.buffer_emissives)], axis=1).reshape(h, w, 6)
            np.savez_compressed(args.output / (name + "-primary.npz"), primary=maps)
            rays = camera.generateRays()
            origin = native(rays.origins[0])
            dirs = native(rays.directions).reshape(h, w, 3)
            quads.at_origin(origin)
            results = {}
            for name_region, (mask, pixels) in samples.items():
                mean_maps = maps[mask].mean(axis=0, dtype=np.float64)
                ri = dict(pixels=int(mask.sum()), native_mean=dict(zip(summary["map_channels"], mean_maps.tolist())))
                counts = Counter()
                errors = []
                for y, x in pixels:
                    d = dirs[y, x]
                    intersections = quads.intersect(d)
                    accepted_ids, accepted_distances = captured[(y, x)]
                    multiplicity = Counter(accepted_ids.tolist())
                    extra = len(accepted_ids) - len(multiplicity)
                    repeated_rays += int(extra > 0)
                    extra_occurrences += extra
                    repeat = [max(1, multiplicity[int(hit[1])]) for hit in intersections]
                    # OptiX can split a primitive across BVH nodes and report it multiple times.
                    # Use only its multiplicity here. Recompute distance, UV, order and weights from triangles.
                    hits = composite(np.repeat(intersections, np.array(repeat, dtype=int), axis=0), opacity)
                    same_order = [h[0] for h in hits] == accepted_ids.tolist()
                    sequence_matches += int(same_order)
                    attribution = native_order_weights(intersections, accepted_ids, accepted_distances, opacity)
                    t_differences.extend(np.abs(np.array([h[1] for h in attribution]) - accepted_distances))
                    sparse = []
                    replay = reduce_hits(hits, tags, emissive)
                    ordered = reduce_hits(attribution, tags, emissive)
                    for i, dist, trans, alpha, weight in attribution:
                        counts[i] += weight
                        point_offset = float((origin + d * dist - plane) @ normal)
                        sparse.append(dict(id=i, ray_distance=float(dist), signed_hit_to_window=point_offset,
                                           transmittance=trans, alpha=alpha, weight=weight,
                                           emissive=float(emissive[i]), candidate=bool(candidate[i])))
                    error = np.abs(replay - maps[y, x])
                    errors.append(error)
                    ordered_errors.append(np.abs(ordered - maps[y, x]))
                    log.write(json.dumps(dict(frame=name, region=name_region, row=int(y), column=int(x),
                              original_camera_z=float(depth[y, x]), native=maps[y, x].tolist(), replay=replay.tolist(),
                              optix_hit_ids=accepted_ids.tolist(), optix_hit_distances=accepted_distances.tolist(),
                              native_order_cpu_replay=ordered.tolist(),
                              matches_native_id_order=same_order, extra_native_occurrences=extra,
                              hits=sparse), allow_nan=False) + "\n")
                errors = np.stack(errors)
                all_errors.extend(errors)
                top = counts.most_common(16)
                for i, weight in counts.items():
                    if name_region == "window_core":
                        all_ids.setdefault(i, Counter())[name] += weight
                ri.update(sparse_rays=len(errors), max_abs_error=errors.max(axis=0).tolist(),
                          top_ids=[dict(id=i, sum_weight=float(s), emissive=float(emissive[i]),
                                        candidate=bool(candidate[i]), center=xyz[i].tolist(),
                                        center_to_window=float(signed_center[i])) for i, s in top])
                results[name_region] = ri
            summary["frames"][name] = results
            print(f"{name}: saved native weight/depth maps and {sum(r['sparse_rays'] for r in results.values())} rays",
                  flush=True)
    errors = np.stack(all_errors)
    ordered_errors = np.stack(ordered_errors)
    # Distance is in scene units. Weight fields are unitless.
    ok = (errors[:, 1] < .005) & (np.delete(errors, 1, axis=1).max(axis=1) < .002)
    summary["sparse_native_validation"] = dict(rays=len(ok), passing=int(ok.sum()), fraction=float(ok.mean()),
                                               distance_tolerance=.005, weight_tolerance=.002,
                                               native_multiplicity_rays=repeated_rays,
                                               extra_native_occurrences=extra_occurrences,
                                               matched_independent_order=sequence_matches,
                                               per_hit_t_q95=float(np.quantile(t_differences, .95)) if t_differences else None,
                                               per_id_attribution="Native accepted order; independently recomputed triangle UV, alpha and transmittance.",
                                               ordered_replay_max_abs_error=ordered_errors.max(axis=0).tolist(),
                                               q95_abs_error=np.quantile(errors, .95, axis=0).tolist())
    top = sorted(all_ids.items(), key=lambda p: sum(p[1].values()), reverse=True)[:64]
    summary["window_core_top_ids"] = [
        dict(id=i, frames=dict(views), total_weight=float(sum(views.values())), candidate=bool(candidate[i]),
             emissive=float(emissive[i]), center=xyz[i].tolist(), center_to_window=float(signed_center[i]))
        for i, views in top]
    save(args.output / "trace-summary.json", summary)
    if (ordered_errors[:, 1] >= .005).any() or (np.delete(ordered_errors, 1, axis=1) >= .002).any():
        raise ValueError("Native-order per-ID attribution fails the existing independent replay tolerances")
    if ok.mean() < .95:
        raise ValueError(f"Only {ok.mean():.2%} of sparse CPU/GPU primary rays matched. Review trace-summary.json.")


if __name__ == "__main__":
    main()
