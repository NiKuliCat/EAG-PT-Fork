"""Render the preselected Kitchen Stage 1 material comparisons through the production OptiX pass."""
import argparse
from collections import Counter
import importlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from _scripts.kitchen_render_comparison import save, sha256


FRAMES = (24, 48, 304, 376)
ERROR_MAX = .20
MASK_COLOR = (116, 125, 135)
PANEL_COLORS = ((22, 15, 39), (69, 42, 107), (145, 56, 109), (216, 89, 85), (247, 160, 90), (253, 235, 166))


def font(size):
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size=size)
    except OSError:
        return ImageFont.load_default()


def heat(value):
    scale = np.linspace(0., ERROR_MAX, len(PANEL_COLORS))
    rgb = np.stack([np.interp(value, scale, channel) for channel in zip(*PANEL_COLORS)], axis=-1)
    return np.rint(rgb).astype(np.uint8)


def display(value):
    x = np.clip(value, 0, 1)
    if x.ndim == 3:
        x = np.where(x <= .0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - .055)
    else:
        x = np.repeat(x[:, :, None], 3, axis=2)
    return np.rint(x * 255).astype(np.uint8)


def panel_images(targets, predictions, valid):
    rows = []
    stats = {}
    for name, target, pred in zip(("BaseColor", "Roughness", "Metallic"), targets, predictions):
        if not np.isfinite(target[valid]).all() or not np.isfinite(pred[valid]).all():
            raise ValueError(f"Nonfinite visible {name}")
        error = np.abs(pred - target)
        if error.ndim == 3:
            error = error.mean(axis=-1)
        stats[name] = float(error[valid].mean(dtype=np.float64))
        tiles = [display(target), display(pred), heat(error)]
        for array in tiles:
            array[~valid] = MASK_COLOR
        rows.append([Image.fromarray(array) for array in tiles])
    return rows, stats


def draw_panel(name, images, stats):
    w, h = images[0][0].size
    panel = Image.new("RGB", (3 * w + 60, 3 * h + 215), "white")
    draw = ImageDraw.Draw(panel)
    draw.text((18, 12), f"Kitchen     /     Stage 1 material reconstruction     /     View {name}",
              font=font(26), fill="#152634")
    for col, col_title in enumerate(("Cycles ground truth", "Stage 1 checkpoint", "Absolute error")):
        draw.text((15 + col * (w + 15), 56), col_title, font=font(20), fill="#263c4c")
    for row, mat in enumerate(("BaseColor", "Roughness", "Metallic")):
        y = 88 + row * (h + 32)
        draw.text((18, y), mat, font=font(17), fill="#263c4c")
        draw.text((2 * (w + 15) + 16, y), f"MAE  {stats[mat]:.5f}", font=font(17), fill="#263c4c")
        for col, tile in enumerate(images[row]):
            panel.paste(tile, (15 + col * (w + 15), y + 25))
    bottom = 3 * h + 164
    draw.text((18, bottom), "BaseColor: sRGB display     Scalars: linear [0, 1]     Gray: masked geometry, emission or unsupported AOV",
              font=font(16), fill="#263c4c")
    bar = heat(np.broadcast_to(np.linspace(0., ERROR_MAX, 154), (12, 154)))
    panel.paste(Image.fromarray(bar), (3 * w - 130, bottom + 6))
    draw.text((3 * w - 150, bottom - 1), "0", font=font(15), fill="#263c4c")
    draw.text((3 * w - 10, bottom + 20), ".20+", font=font(15), fill="#263c4c")
    return panel


def metal_counts(prediction, target, valid):
    pred, gt = prediction[valid], target[valid]
    if not np.isfinite(pred).all() or not np.isfinite(gt).all():
        raise ValueError("Nonfinite visible metallic value")
    positive, estimated = gt > .5, pred > .5
    error = np.abs(pred - gt)
    return Counter({"true_positive": int((positive & estimated).sum()),
                    "false_positive": int((~positive & estimated).sum()),
                    "true_negative": int((~positive & ~estimated).sum()),
                    "false_negative": int((positive & ~estimated).sum()),
                    "absolute_error_positive": float(error[positive].sum(dtype=np.float64)),
                    "absolute_error_negative": float(error[~positive].sum(dtype=np.float64))})


def metal_scores(counts):
    tp, fp, tn, fn = [counts[key] for key in ("true_positive", "false_positive", "true_negative", "false_negative")]
    def ratio(value, denominator):
        return value / denominator if denominator else None
    return {**counts, "gt_positive_pixels": tp + fn, "gt_negative_pixels": tn + fp,
            "mae_gt_positive": ratio(counts["absolute_error_positive"], tp + fn),
            "mae_gt_negative": ratio(counts["absolute_error_negative"], tn + fp),
            "precision": ratio(tp, tp + fp), "recall": ratio(tp, tp + fn), "iou": ratio(tp, tp + fp + fn)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest_path = args.dataset / "transforms.json"
    cameras = json.loads(manifest_path.read_text(encoding="utf-8"))["frames"]
    args.frames = [int(frame["file_name"].split("-")[0]) for frame in cameras[::8]]
    if len(cameras) != 400 or len(set(args.frames)) != 50 or not set(FRAMES).issubset(args.frames):
        raise ValueError("Expected the 50-camera Kitchen held-out split")
    args.output.mkdir(parents=True, exist_ok=False)
    rows = {}
    metal_by_view, metal_pooled, coverage = {}, Counter(), Counter()
    material_sums, material_counts, material_by_view = Counter(), Counter(), {}
    evaluator = importlib.import_module("_scripts.evaluate-pbr-stage1")
    overview = Image.new("RGB", (6 * 250 + 85, 4 * 196 + 58), "white")
    draw = ImageDraw.Draw(overview)
    headings = ("BaseColor GT", "BaseColor predicted", "BaseColor error", "Roughness GT", "Roughness predicted", "Roughness error")
    for col, title in enumerate(headings):
        draw.text((69 + 250 * col, 15), title, font=font(17), fill="#263c4c")

    def observe(label, camera, base, roughness, metallic, valid):
        name = Path(camera.name).name
        index = int(name.split("-")[0])
        if name in metal_by_view:
            raise ValueError(f"Unexpected camera {name}")
        target_metal = camera.gt_image_metallic[0].numpy()
        if not np.isfinite(target_metal[valid]).all():
            raise ValueError(f"Nonfinite visible target metallic at {name}")
        target_base, target_rough = camera.gt_image_basecolor[:3].numpy(), camera.gt_image_roughness[0].numpy()
        signal = np.maximum(np.abs(target_base).max(axis=0), np.maximum(np.abs(target_rough), np.abs(target_metal)))
        supported = valid & (signal >= 1e-6)
        mask_counts = {"supported": int(supported.sum()), "joint_zero_visible": int((valid & ~supported).sum()),
                       "nonvisible_or_emissive": int((~valid).sum())}
        coverage.update(mask_counts)
        counts = metal_counts(metallic, target_metal, supported)
        metal_by_view[name] = {**metal_scores(counts), "coverage": mask_counts}
        metal_pooled.update(counts)
        masks = evaluator.roughness_masks(target_rough, supported)
        totals = evaluator.measure_materials(base, roughness, target_base, target_rough, supported, masks)
        material_by_view[name] = evaluator.summarize(totals)
        for key, (error, count) in totals.items():
            material_sums[key] += error
            material_counts[key] += count
        if index not in FRAMES:
            return
        expected = (target_base.transpose(1, 2, 0), target_rough, target_metal)
        images, stats = panel_images(expected, (base.transpose(1, 2, 0), roughness, metallic), supported)
        panel = draw_panel(name, images, stats)
        out = args.output / f"view-{index:04d}.png"
        panel.save(out)
        rows[name] = {"coverage": mask_counts, "mae": stats, "png_sha256": sha256(out)}
        y = 42 + 196 * FRAMES.index(index)
        draw.text((12, y + 70), f"{index:03d}", font=font(18), fill="#263c4c")
        for col, tile in enumerate(images[0] + images[1]):
            overview.paste(tile.resize((243, 162), Image.Resampling.LANCZOS), (68 + 250 * col, y))
    audit = evaluator.evaluate(args, [("stage1", args.checkpoint)], visible_audit=True, on_material=observe)
    if len(rows) != len(FRAMES) or len(metal_by_view) != 50:
        raise ValueError("Incomplete material panels")
    draw.text((69, 4 * 196 + 12), "Common linear error range 0 to 0.20 (dark to bright).  Gray marks excluded pixels.",
              font=font(16), fill="#263c4c")
    overview.save(args.output / "overview.png")
    save(args.output / "figures.json", {
        "checkpoint": str(args.checkpoint), "checkpoint_sha256": sha256(args.checkpoint),
        "cameras_sha256": sha256(manifest_path), "panel_indices": FRAMES,
        "selection": "Original GT window and metallic coverage among the preregistered eight new-light cameras.",
        "gaussians": audit["gaussian_count"], "error_range": [0, ERROR_MAX], "per_view": rows,
        "material_50views": {"aggregate": evaluator.summarize(
            {k: (v, material_counts[k]) for k, v in material_sums.items()}), "per_view": material_by_view},
        "metallic_50views": {"criterion": "On supported pixels classify both materials by linear metallic > 0.5.",
                             "coverage": coverage, "pooled": metal_scores(metal_pooled), "per_view": metal_by_view},
        "mask": "Finite material labels, finite 0 < GT depth < 1e8, max abs emission <= 1e-6, and at least one GT BaseColor/Roughness/Metallic component of magnitude >= 1e-6. Joint-zero visible AOVs are counted separately as potentially unsupported.",
    })


if __name__ == "__main__":
    main()
