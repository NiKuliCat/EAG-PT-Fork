"""Score a paired light removal experiment against camera-registered linear EXRs."""
import argparse
from pathlib import Path

import numpy as np

from _scripts.diagnose_kitchen_relighting import (
    ARCHIVE, CUSTOM, RGB, Inputs, emitter_body, manifest, regions, registered_name,
    removed_window_regions, render,
)
from _scripts.kitchen_render_comparison import save


def frame_ids(text):
    if not text:
        return []
    ids = [int(x) for x in text.split(",")]
    if len(set(ids)) != len(ids) or min(ids) < 0:
        raise ValueError("Camera IDs must be distinct nonnegative integers")
    return ids


def camera_id(name):
    return int(Path(name).name.split("-")[0])


def matched_cameras(source, original, relit, selection):
    if selection == "all":
        names = [registered_name(relit, source, e) for e in relit["frames"]]
        ids = [camera_id(n) for n in names]
    else:
        ids = frame_ids(selection)
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("The reference manifest must resolve to unique source camera IDs")
    cameras = {}
    for i in ids:
        entry, = [e for e in source["frames"] if camera_id(e["file_name"]) == i]
        cameras[i] = (entry["file_name"], registered_name(source, original, entry),
                      registered_name(source, relit, entry))
    return cameras


def load_gt(inp, root, name):
    layouts = [layout for layout in (CUSTOM, ARCHIVE) if (root / layout["rgb"]).is_dir()]
    if len(layouts) != 1:
        raise ValueError(f"Expected exactly one linear EXR data layout in {root}")
    layout, = layouts
    return {k: inp.exr(root / layout[k] / (name + ".exr"), kind)
            for k, kind in (("rgb", RGB), ("emit", "emitter"), ("depth", "scalar"))}


def srgb(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= .0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - .055)


def psnr(error_squared, mask):
    # Match UTILITIES_IMAGE.Psnr: transform and clip first, average the three channel PSNRs.
    if not mask.any():
        return None
    mse = error_squared[mask].mean(axis=0, dtype=np.float64)
    return float(-10 * np.log10(np.maximum(mse, 1e-15)).mean())


def score_pixels(pred, gt, gt_srgb, masks):
    mae = np.abs(pred - gt).mean(axis=-1)
    error_squared = (srgb(pred) - gt_srgb) ** 2
    sizes = {k: int(v.sum()) for k, v in masks.items()}
    return {
        "region": {k: {"pixels": sizes[k], "mae": float(mae[m].mean(dtype=np.float64)) if sizes[k] else None}
                   for k, m in masks.items()},
        "full_psnr": psnr(error_squared, masks["full"]),
        "outside_psnr": psnr(error_squared, masks["outside"]),
    }


def perceptual_scores(pred, gt):
    import torch
    from libraries.utilities import UTILITIES_COLOUR, UTILITIES_IMAGE, UTILITY_FLIP

    with torch.no_grad():
        a, b = [torch.as_tensor(np.ascontiguousarray(x.transpose(2, 0, 1)), device="cuda") for x in (pred, gt)]
        x, y = [UTILITIES_COLOUR.LinearToSrgb(t).clamp(0, 1) for t in (a, b)]
        return {"lpips": float(UTILITIES_IMAGE.Lpips(x, y).item()),
                "hdr_flip": float(UTILITY_FLIP.CalculateFlipValues(image_test=a, image_reference=b)[1])}


def score_group(rows, ids):
    if not ids:
        return None
    out = {"frame_ids": ids}
    if "original_full" in rows[ids[0]]:
        out["original_full"] = {
            mode: {metric: float(np.mean([rows[i]["original_full"][mode][metric] for i in ids]))
                   for metric in ("mae", "psnr")} for mode in ("noisy", "denoised")
        }
    for label in ("baseline", "candidate"):
        out[label] = {}
        for mode in ("noisy", "denoised"):
            views = [rows[i][label][mode] for i in ids]
            scores = {}
            for key in views[0]:
                if key == "region":
                    continue
                vals = [v[key] for v in views if v[key] is not None]
                scores[key] = float(np.mean(vals)) if vals else None
            scores["region"] = {}
            for key in views[0]["region"]:
                values = [v["region"][key] for v in views]
                n = sum(v["pixels"] for v in values)
                present = [v for v in values if v["pixels"]]
                scores["region"][key] = {
                    "pixels": n, "views_with_pixels": len(present),
                    "mae": sum(v["pixels"] * v["mae"] for v in present) / n if n else None,
                    "equal_view_mae": float(np.mean([v["mae"] for v in present])) if present else None,
                }
            out[label][mode] = scores
    a, b = (out[key]["denoised"] for key in ("baseline", "candidate"))
    core_a, core_b = (s["region"]["window_background_core"]["mae"] for s in (a, b))
    ratio = core_b / core_a if core_a is not None and core_a > 0 else None
    delta = b["outside_psnr"] - a["outside_psnr"] if a["outside_psnr"] is not None else None
    checks = {"core_mae_at_most_half": ratio <= .5 if ratio is not None else None,
              "full_mae_reduced": b["region"]["full"]["mae"] < a["region"]["full"]["mae"],
              "outside_psnr_noninferior": delta >= -.2 if delta is not None else None}
    out.update(core_mae_ratio=ratio, outside_psnr_delta_db=delta, checks=checks,
               passed=all(checks.values()) if None not in checks.values() else None)
    out["worst_full_mae_delta_first"] = sorted(ids, key=lambda i: rows[i]["baseline"]["denoised"]["region"]["full"]["mae"]
                                              - rows[i]["candidate"]["denoised"]["region"]["full"]["mae"])[:5]
    out["outside_psnr_drop_over_0p2db"] = [
        i for i in ids if rows[i]["baseline"]["denoised"]["outside_psnr"] is not None
        and rows[i]["candidate"]["denoised"]["outside_psnr"] - rows[i]["baseline"]["denoised"]["outside_psnr"] < -.2
    ]
    return out


def render_directory(folders, name, spp):
    matches = [p for p in folders if any(p.glob(f"{name}_spp{spp}_radiance_noisy*.exr"))]
    if len(matches) != 1:
        raise ValueError(f"Expected one A8 output directory for {name} at {spp} SPP, found {matches}")
    return matches[0]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, required=True, help="Original training-source camera manifest and PBR AOVs")
    p.add_argument("--paired-root", type=Path, required=True)
    p.add_argument("--relit-gt", type=Path, help="Override the default paired-root/relit for a new light placement")
    p.add_argument("--baseline", nargs="+", type=Path, required=True)
    p.add_argument("--candidate", nargs="+", type=Path, required=True)
    p.add_argument("--original-render", nargs="+", type=Path, help="Common unedited S0 render(s) for original and relit-minus-original full-frame MAE")
    p.add_argument("--frames", default="all", help="Original camera IDs or all registered cameras in the relit manifest")
    p.add_argument("--seen", default="", help="IDs previously used in diagnostics or rule selection")
    p.add_argument("--gate-frames", help="Optional primary diagnostic subset, e.g. 40,120,240,320")
    p.add_argument("--original-emitter-strength", type=float, default=16.032)
    p.add_argument("--spp", type=int, default=64)
    p.add_argument("--perceptual", action="store_true", help="Also calculate denoised LPIPS and HDR-FLIP using the project environment")
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    if args.output.exists() or not np.isfinite(args.original_emitter_strength) or args.original_emitter_strength <= 0 or args.spp < 1:
        p.error("Expected a new output file, positive SPP and finite positive source strength")
    inp = Inputs()
    original_root = args.paired_root / "original"
    relit_root = args.relit_gt or args.paired_root / "relit"
    source, original, relit = [manifest(inp, root) for root in (args.dataset, original_root, relit_root)]
    cameras = matched_cameras(source, original, relit, args.frames)
    primary = list(cameras) if args.gate_frames is None else frame_ids(args.gate_frames)
    if not primary or set(primary) - set(cameras):
        p.error("Gate frames must be selected for scoring")
    seen = set(frame_ids(args.seen))
    rows = {}
    for i, (name, original_name, relit_name) in cameras.items():
        a = load_gt(inp, original_root, original_name)
        b = load_gt(inp, relit_root, relit_name)
        depth, rough, metal = [inp.exr(args.dataset / folder / (name + ".exr"), "scalar")
                               for folder in ("Depth", "Roughness", "Metallic")]
        masks = regions(a, b, {"depth": depth}, rough, metal, 1e-6)
        removed = masks["removed_emitter"]
        masks.update(removed_window_regions(a, b, removed, args.original_emitter_strength))
        masks["outside"] = ~removed
        neighbors = np.lib.stride_tricks.sliding_window_view(np.pad(removed, 2), (5, 5)).any(axis=(-2, -1))
        masks["neighbor_surface"] = neighbors & masks["unchanged_nonemissive"]
        gt_srgb = srgb(b["rgb"])
        row = {"source_camera": name, "original_camera": original_name, "relit_camera": relit_name}
        s0 = None
        if args.original_render:
            s0 = render(inp, render_directory(args.original_render, name, args.spp), name, args.spp)
            row["original_full"] = {}
            for mode in ("noisy", "denoised"):
                row["original_full"][mode] = {
                    "mae": float(np.abs(s0[mode] - a["rgb"]).mean(dtype=np.float64)),
                    "psnr": psnr((srgb(s0[mode]) - srgb(a["rgb"])) ** 2, masks["full"]),
                }
        for label, folders in (("baseline", args.baseline), ("candidate", args.candidate)):
            folder = render_directory(folders, name, args.spp)
            rendered = render(inp, folder, name, args.spp)
            row[label] = {mode: score_pixels(rendered[mode], b["rgb"], gt_srgb, masks) for mode in ("noisy", "denoised")}
            if s0 is not None:
                for mode in ("noisy", "denoised"):
                    response_error = (rendered[mode] - s0[mode]) - (b["rgb"] - a["rgb"])
                    row[label][mode]["response_full_mae"] = float(np.abs(response_error).mean(dtype=np.float64))
            row[label]["emitter_body"] = emitter_body(rendered, b, masks["relit_emitter"])
            if args.perceptual:
                row[label]["denoised"].update(perceptual_scores(rendered["denoised"], b["rgb"]))
        rows[i] = row
    save(args.output, {
        "spp": args.spp, "original_emitter_strength": args.original_emitter_strength,
        "method": "MAE uses unclipped linear RGB and region pixel weighting. PSNR is the arithmetic mean across frames of clipped-sRGB channel-average PSNR (150 dB channel ceiling). Outside is the complement of removed original emitter pixels. Neighbor surface is a common nonemissive surface within two pixels of removed emitter. Empty core gates are unevaluable.",
        "groups": {"all": score_group(rows, list(rows)), "primary": score_group(rows, primary),
                   "seen": score_group(rows, [i for i in rows if i in seen]),
                   "other": score_group(rows, [i for i in rows if i not in seen])},
        "per_view": rows, "input_sha256": inp.hashes,
    })


if __name__ == "__main__":
    main()
