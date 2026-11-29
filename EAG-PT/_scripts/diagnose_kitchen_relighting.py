"""Compare Kitchen A8 original/relit radiance with camera-registered linear EXRs on CPU."""
import argparse
import json
from pathlib import Path

import numpy as np

from _scripts.kitchen_render_comparison import FRAMES, save, sha256


RGB = ("R", "G", "B")
XYZ = ("X", "Y", "Z")
LUMA = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
CUSTOM = dict(rgb="Image", depth="Depth", normal="Normal", emit="Emit")
ARCHIVE = dict(rgb="Radiance-exr", depth="Depth-exr", normal="Normal-exr", emit="Emissive-exr")
CHANNELS = dict(rgb=RGB, depth="scalar", normal=XYZ, emit="emitter")


class Inputs:
    def __init__(self):
        self.hashes = {}
        self.shape = None

    def track(self, path):
        if str(path) not in self.hashes:
            self.hashes[str(path)] = sha256(path)
        return path

    def exr(self, path, kind):
        import OpenImageIO as oiio

        self.track(path)
        inp = oiio.ImageInput.open(str(path))
        if not inp:
            raise ValueError(f"Failed to open {path}: {oiio.geterror()}")
        try:
            spec = inp.spec()
            names = [str(name).split(".")[-1].upper() for name in spec.channelnames]
            image = np.asarray(inp.read_image(format=oiio.BASETYPE.FLOAT), dtype=np.float32)
        finally:
            inp.close()
        image = image.reshape(spec.height, spec.width, len(names))
        if self.shape is None:
            self.shape = image.shape[:2]
        if self.shape != image.shape[:2]:
            raise ValueError(f"Image shape mismatch in {path}: {image.shape} vs {self.shape}")
        if kind == "scalar" or (kind == "emitter" and not set(RGB).issubset(names)):
            if len(names) != 1 and not set(RGB).issubset(names):
                raise ValueError(f"Unknown scalar channel names in {path}: {names}")
            result = image[..., names.index("R") if "R" in names else 0]
        else:
            channels = RGB if kind == "emitter" else kind
            if not set(channels).issubset(names):
                raise ValueError(f"Missing {channels} channels in {path}: {names}")
            result = np.ascontiguousarray(image[..., [names.index(c) for c in channels]])
            if kind == "emitter":
                result = result.max(axis=-1)
        if not np.isfinite(result).all():
            raise ValueError(f"Nonfinite {kind} in {path}")
        return result


def manifest(inputs, root):
    return json.loads(inputs.track(root / "transforms.json").read_text(encoding="utf-8"))


def registered_name(source, target, entry):
    for key in ("fx", "fy", "cx", "cy"):
        np.testing.assert_allclose(source[key], target[key], rtol=0, atol=1e-9)
    pose = np.asarray(entry["transform_matrix"])
    matches = [f["file_name"] for f in target["frames"]
               if np.allclose(f["transform_matrix"], pose, rtol=0, atol=1e-7)]
    if len(matches) != 1:
        raise ValueError(f"{entry['file_name']} has {len(matches)} pose matches")
    return matches[0]


def gt(inputs, root, name, layout):
    return {k: inputs.exr(root / folder / (name + ".exr"), CHANNELS[k])
            for k, folder in layout.items()}


def render(inputs, folder, name, spp):
    result = {}
    for field, pattern in (("noisy", "noisy*"), ("denoised", "duration*_denoised*")):
        matches = list(folder.glob(f"{name}_spp{spp}_radiance_{pattern}.exr"))
        if len(matches) != 1:
            raise ValueError(f"Expected one {field} for {name} at {spp} SPP in {folder}: {matches}")
        result[field] = inputs.exr(matches[0], RGB)
    for field in ("direct", "indirect", "emission", "shadow"):
        result[field] = inputs.exr(folder / f"{name}_{field}.exr", "scalar" if field == "shadow" else RGB)
    return result


def hit(depth):
    return (depth > 0) & (depth < 1.e8)


def same_surface(left, right):
    return hit(left) & hit(right) & (np.abs(left - right) <= 0.02)


def q(values, levels):
    if not values.size:
        return None
    return np.quantile(values, levels).tolist()


def mean(values):
    return float(np.mean(values, dtype=np.float64)) if values.size else None


def regions(a, b, material, rough, metal, emitter_threshold):
    ea, eb = a["emit"] > emitter_threshold, b["emit"] > emitter_threshold
    common = same_surface(a["depth"], b["depth"]) & ~ea & ~eb
    material_aligned = same_surface(a["depth"], material["depth"]) & common
    diffuse = material_aligned & (metal <= .05) & (rough >= .5)
    glossy = material_aligned & (rough < .25)
    y = b["rgb"] @ LUMA
    def tail(mask, quantile, upper):
        if not mask.any():
            return mask
        threshold = np.quantile(y[mask], quantile)
        return mask & ((y >= threshold) if upper else (y <= threshold))
    return {
        "full": np.ones_like(common), "unchanged_nonemissive": common,
        "relit_emitter": eb, "removed_emitter": ea & ~eb,
        "rough_diffuse": diffuse, "metal": material_aligned & (metal > .5),
        "dark_diffuse_proxy": tail(diffuse, .1, False),
        "bright_glossy_proxy": tail(glossy, .9, True),
    }


def error_metrics(pred, ref, masks):
    diff = pred - ref
    pixel = np.abs(diff).mean(axis=-1)
    ydiff = diff @ LUMA
    total = pixel.sum(dtype=np.float64)
    stats = {}
    for key, mask in masks.items():
        vals = pixel[mask]
        stats[key] = {
            "pixels": int(vals.size), "mae": mean(vals),
            "q50_q90_q99": q(vals, [.5, .9, .99]),
            "luma_bias": mean(ydiff[mask]), "gt_luma": mean((ref[mask] @ LUMA)),
            "l1_share": float(vals.sum(dtype=np.float64) / total) if total and vals.size else None,
        }
        if key.startswith("window_") or key == "removed_emitter":
            item = stats[key]
            item["frame_pixel_share"] = vals.size / pixel.size
            item["pred_luma"] = item["gt_luma"] + item["luma_bias"] if vals.size else None
    return stats


def removed_window_regions(original, relit, removed, emitter_strength=16.032):
    # Require a 2-pixel margin from the edge of the full-strength original emitter.
    solid = removed & (original["emit"] >= 0.99 * emitter_strength)
    patches = np.lib.stride_tricks.sliding_window_view(np.pad(solid, 2), (5, 5))
    core = patches.all(axis=(-2, -1))
    surface = hit(relit["depth"])
    masks = {f"window_{destination}_{part}": removed & depth_mask & panel_mask
             for destination, depth_mask in (("background", ~surface), ("surface", surface))
             for part, panel_mask in (("core", core), ("transition", ~core))}
    masks["window_background_core_black"] = masks["window_background_core"] & (
        np.max(np.abs(relit["rgb"]), axis=-1) <= 1.e-4)
    return masks


def cross_source(a, b):
    # A single best-fit positive scale maps RGB A onto RGB B. Fitting and scoring
    # use the same diagnostic frame; this gain is never applied to the renderer.
    A, B = a["rgb"], b["rgb"]
    denom = (A * A).sum(dtype=np.float64)
    gain = max(0., float((A * B).sum(dtype=np.float64) / denom)) if denom else None
    za, zb = a["depth"], b["depth"]
    visible = hit(za) & hit(zb)
    aligned = same_surface(za, zb)
    na, nb = a["normal"], b["normal"]
    norms = np.linalg.norm(na, axis=-1) * np.linalg.norm(nb, axis=-1)
    nm = aligned & (norms > 1.e-6)
    cos = (na[nm] * nb[nm]).sum(axis=-1) / norms[nm]
    return {
        "linear_mae": mean(np.abs(A - B)), "source_luma": mean(A @ LUMA), "target_luma": mean(B @ LUMA),
        "ls_gain_source_to_target": gain, "scaled_mae": mean(np.abs(A * gain - B)) if gain is not None else None,
        "joint_depth_hits": int(visible.sum()), "depth_agree_0p02": int(aligned.sum()),
        "depth_abs_q50_q95": q(np.abs(za[visible] - zb[visible]), [.5, .95]),
        "normal_angle_samples": int(nm.sum()), "normal_degrees_q50_q95": q(np.degrees(np.arccos(np.clip(cos, -1, 1))), [.5, .95]),
    }


def analyze_pair(a, b, s0, s100, masks):
    result = {}
    for label in ("noisy", "denoised"):
        result[label] = {
            "original": error_metrics(s0[label], a["rgb"], masks),
            "relit": error_metrics(s100[label], b["rgb"], masks),
            "response": error_metrics(s100[label] - s0[label], b["rgb"] - a["rgb"], masks),
        }
    result["relit_a8_region_means"] = {
        key: {field: mean(values[mask] if field == "shadow" else values[mask] @ LUMA)
              for field, values in s100.items() if field in ("direct", "indirect", "emission", "shadow")}
        for key, mask in masks.items()
    }
    return result


def emitter_body(s100, b, mask):
    ys, xs = np.nonzero(mask)
    values = s100["emission"] @ LUMA
    gt_y = b["rgb"] @ LUMA
    # Use half the median true emitting-surface luminance as a reproducible
    # threshold on the A8 primary emission, including possible off-mask leakage.
    threshold = float(np.median(gt_y[mask]) * .5) if xs.size else None
    out = {"gt_pixels": int(xs.size), "threshold": threshold}
    if threshold is None or threshold <= 0:
        return out
    estimate = values > threshold
    ey, ex = np.nonzero(estimate)
    overlap = int((estimate & mask).sum())
    union = int((estimate | mask).sum())
    out.update(gt_center_xy=[mean(xs), mean(ys)], a8_center_xy=[mean(ex), mean(ey)],
               a8_primary_pixels=int(ex.size), intersection=overlap, iou=overlap / union,
               gt_mean_inside=mean(gt_y[mask]), a8_primary_mean_inside=mean(values[mask]),
               a8_primary_sum_inside_fraction=float(values[mask].sum(dtype=np.float64) /
                           values.sum(dtype=np.float64)) if values.sum(dtype=np.float64) else None)
    return out


def parse_args():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--render-root", type=Path, default=Path("_output/kitchen-cache-750f68b-400/render"))
    cli.add_argument("--dataset", type=Path, default=Path("data/dataset-kitchen"))
    cli.add_argument("--archive-original", type=Path, default=Path("_data/Blender/kitchen"))
    cli.add_argument("--archive-relit", type=Path, default=Path("_data/Blender/kitchen-relighted"))
    cli.add_argument("--paired-root", type=Path)
    cli.add_argument("--high-original", type=Path)
    cli.add_argument("--high-relit", type=Path)
    cli.add_argument("--ball-original", type=Path)
    cli.add_argument("--ball-relit", type=Path)
    args = cli.parse_args()
    for a, b in ((args.high_original, args.high_relit), (args.ball_original, args.ball_relit)):
        if (a is None) != (b is None):
            cli.error("Supply both original and relit directories for each additional render pair")
    return args


def main():
    args = parse_args()
    inp = Inputs()
    source = manifest(inp, args.dataset)
    roots = {"archive_original": args.archive_original, "archive_relit": args.archive_relit}
    if args.paired_root:
        roots.update(paired_original=args.paired_root / "original", paired_relit=args.paired_root / "relit")
    manifests = {k: manifest(inp, v) for k, v in roots.items()}
    rows = {}
    for i in FRAMES + ([128] if args.ball_original else []):
        entry, = [f for f in source["frames"][::8] if int(f["file_name"].split("-")[0]) == i]
        name = entry["file_name"]
        custom = gt(inp, args.dataset, name, CUSTOM)
        rough, metal = [inp.exr(args.dataset / pas / (name + ".exr"), "scalar")
                        for pas in ("Roughness", "Metallic")]
        refs = {k: gt(inp, root, registered_name(source, manifests[k], entry),
                      ARCHIVE if k.startswith("archive") else CUSTOM) for k, root in roots.items()}
        ao, ar = refs["archive_original"], refs["archive_relit"]
        row = {"name": name, "agreement": {"custom_to_archive_original": cross_source(custom, ao)}}
        refpairs = {"archive": (ao, ar, .5)}
        if args.paired_root:
            po, pr = refs["paired_original"], refs["paired_relit"]
            row["agreement"].update(paired_to_custom_original=cross_source(po, custom),
                                    paired_to_archive_relit=cross_source(pr, ar))
            refpairs["paired"] = (po, pr, 1.e-6)
        variants = {"spp64": (64, [args.render_root / s / "2-pathtracing-spp64" for s in ("s0", "s100")])}
        if i == 128:
            variants = {"spp64": (64, [args.ball_original, args.ball_relit])}
        if i == 120 and args.high_original:
            variants["spp256"] = (256, [args.high_original, args.high_relit])
        low = None
        for tag, (spp, folders) in variants.items():
            a, b = [render(inp, p, name, spp) for p in folders]
            output = {}
            for ref, (original, relit, threshold) in refpairs.items():
                masks = regions(original, relit, custom, rough, metal, threshold)
                if ref == "paired":
                    masks.update(removed_window_regions(original, relit, masks["removed_emitter"]))
                output[ref] = analyze_pair(original, relit, a, b, masks)
                output[ref]["emitter_body"] = emitter_body(b, relit, masks["relit_emitter"])
                if low is not None:
                    output[ref]["spp256_vs_spp64"] = {
                        s: {k: error_metrics(current[k], previous[k], masks) for k in ("noisy", "denoised")}
                        for s, current, previous in (("original", a, low[0]), ("relit", b, low[1]))
                    }
            full = {"full": np.ones(inp.shape, dtype=bool)}
            output["custom_original"] = {k: error_metrics(a[k], custom["rgb"], full)["full"] for k in ("noisy", "denoised")}
            row[tag] = output
            low = (a, b)
        rows[str(i)] = row
    aggregate = {}
    for ref in refpairs:
        aggregate[ref] = {}
        for mode in ("denoised", "noisy"):
            aggregate[ref][mode] = {}
            for scene in ("original", "relit", "response"):
                frame_regions = [rows[str(i)]["spp64"][ref][mode][scene] for i in FRAMES]
                agg = {}
                for key in frame_regions[0]:
                    total = sum(r[key]["pixels"] for r in frame_regions)
                    agg[key] = {"pixels": total}
                    for metric in ("mae", "luma_bias", "gt_luma"):
                        weighted = sum((r[key][metric] or 0) * r[key]["pixels"] for r in frame_regions)
                        agg[key][metric] = weighted / total if total else None
                    if key.startswith("window_") or key == "removed_emitter":
                        full_pixels = sum(r["full"]["pixels"] for r in frame_regions)
                        full_l1 = sum(r["full"]["mae"] * r["full"]["pixels"] for r in frame_regions)
                        agg[key]["frame_pixel_share"] = total / full_pixels
                        agg[key]["l1_share"] = (agg[key]["mae"] or 0) * total / full_l1 if full_l1 else None
                        agg[key]["pred_luma"] = agg[key]["gt_luma"] + agg[key]["luma_bias"] if total else None
                aggregate[ref][mode][scene] = agg
    save(args.output, {"heldout": FRAMES, "additional_emitter_view": 128 if args.ball_original else None,
         "units": "linear RGB, unclipped; MAE is mean of absolute RGB channels. Response is relit minus original.",
         "regions": "Overlapping masks. Unchanged = nonemitting in both GTs with valid depth differing <=0.02. Material regions also require matching custom depth. Dark diffuse = bottom relit-luminance decile of metallic<=0.05 and roughness>=0.5. Bright glossy = top decile on roughness<0.25. Archive emitter>0.5, paired max Emit RGB>1e-6.",
         "window_regions": "Paired GT only. The four background/surface x core/transition masks partition the removed emitter. Surface depth in (0,1e8). Core requires every pixel in the 5x5 neighborhood to be removed and have original max Emit RGB >=0.99*16.032. Background core black is its subset with max absolute relit GT RGB <=1e-4. Mean predicted luma = gt_luma + luma_bias.",
         "region_stats": "Per-frame quantiles use per-pixel mean absolute RGB error. l1_share = fraction of all image absolute RGB error. gt_luma is signed for response. Regional component means use the A8 relit EXRs. Denoising is applied to each input before response subtraction.",
         "aggregate": aggregate, "frames": rows, "sha256": inp.hashes})


if __name__ == "__main__":
    main()
