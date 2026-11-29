"""Audit Kitchen Stage 1 material reconstruction on all 50 held-out original-light views."""
import argparse
import importlib
import json
from pathlib import Path

import numpy as np

from _scripts.kitchen_render_comparison import save, sha256


CHANNELS = ("red", "green", "blue", "roughness")
ERROR_NAMES = ("basecolor_pixel", "roughness", "roughness_boundary")
RANGE_TOL = 1e-5


def visible_material_mask(depth, emit):
    return ((depth > 0) & (depth < 1e8) & np.isfinite(depth)
            & (np.abs(emit).max(axis=0) <= 1e-6))


def quantiles(errors):
    if not errors.size:
        return None
    return dict(zip(("p50", "p90", "p95", "p99"), np.quantile(errors, [.5, .9, .95, .99]).tolist()))


class MaterialAudit:
    """Accumulate exact pixel-weighted error percentiles and channel-wise variance explained."""

    def __init__(self):
        self.errors = {key: [] for key in ERROR_NAMES}
        self.views = {}
        self.count = 0
        # First axis distinguishes prediction and GT. Second axis is R, G, B, roughness.
        self.sums = np.zeros((2, 4))
        self.squares = np.zeros((2, 4))
        self.minimum = np.full((2, 4), np.inf)
        self.maximum = np.full((2, 4), -np.inf)
        self.outside = np.zeros((2, 4), dtype=np.int64)
        self.residual_squares = np.zeros(4)
        self.supported_pixels = 0
        self.supported_error = np.zeros(2)

    def observe(self, name, base, rough, target_base, target_rough, valid, boundary):
        if name in self.views or not valid.any():
            raise ValueError(f"Duplicate or empty camera in material audit: {name}")
        prediction = np.vstack((base[:, valid], rough[valid]))
        target = np.vstack((target_base[:, valid], target_rough[valid]))
        if not (np.isfinite(prediction).all() and np.isfinite(target).all()):
            raise ValueError(f"Nonfinite visible material in {name}")
        self.count += prediction.shape[1]
        for i, samples in enumerate((prediction, target)):
            self.sums[i] += samples.sum(axis=1, dtype=np.float64)
            self.squares[i] += np.einsum("ij,ij->i", samples, samples, dtype=np.float64)
            self.minimum[i] = np.minimum(self.minimum[i], samples.min(axis=1))
            self.maximum[i] = np.maximum(self.maximum[i], samples.max(axis=1))
            self.outside[i] += np.count_nonzero((samples < -RANGE_TOL) | (samples > 1 + RANGE_TOL), axis=1)
        residual = np.abs(prediction - target)
        self.residual_squares += np.einsum("ij,ij->i", residual, residual, dtype=np.float64)
        errors = (residual[:3].mean(axis=0), residual[3].copy(), np.abs((rough - target_rough)[boundary]))
        supported = np.abs(target).max(axis=0) >= 1e-6
        n = int(supported.sum())
        sums = np.array([err[supported].sum(dtype=np.float64) for err in errors[:2]])
        self.supported_pixels += n
        self.supported_error += sums
        row = {"joint_zero_pixels": int(supported.size - n), "supported_pixels": n,
               "supported_basecolor_mae": sums[0] / n if n else None,
               "supported_roughness_mae": sums[1] / n if n else None}
        for key, values in zip(ERROR_NAMES, errors):
            row[key] = {"pixels": int(values.size), "quantiles": quantiles(values),
                        "mae": float(values.mean(dtype=np.float64)) if values.size else None}
            self.errors[key].append(values)
        self.views[name] = row

    def finish(self):
        if not self.count:
            raise ValueError("No visible material samples in audit")
        variance = np.maximum(0.0, self.squares / self.count - (self.sums / self.count) ** 2)
        channels = {}
        for j, key in enumerate(CHANNELS):
            fields = {}
            for i, label in enumerate(("pred", "gt")):
                fields[label] = {"min": float(self.minimum[i, j]), "max": float(self.maximum[i, j]),
                                 "mean": float(self.sums[i, j] / self.count), "std": float(np.sqrt(variance[i, j])),
                                 "out_of_range_pixels": int(self.outside[i, j])}
            mse = self.residual_squares[j] / self.count
            fields["rmse"] = float(np.sqrt(mse))
            fields["r2"] = float(1 - mse / variance[1, j]) if variance[1, j] > 1e-14 else None
            channels[key] = fields
        worst = {}
        for metric in ERROR_NAMES:
            nonempty = [name for name in self.views if self.views[name][metric]["pixels"]]
            worst[metric] = sorted(nonempty, key=lambda name: -self.views[name][metric]["mae"])[:5]
        n = self.supported_pixels
        return {"valid_pixels": self.count, "joint_zero_pixels": self.count - n, "supported_pixels": n,
                "supported_basecolor_mae": self.supported_error[0] / n if n else None,
                "supported_roughness_mae": self.supported_error[1] / n if n else None,
                "channels": channels, "worst_five_by_mae": worst,
                "pooled_error_quantiles": {k: quantiles(np.concatenate(parts)) for k, parts in self.errors.items()},
                "per_view": self.views}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--checkpoint", action="append", nargs=2, required=True, metavar=("LABEL", "PLY"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    checkpoints = [(label, Path(path)) for label, path in args.checkpoint]
    if args.output.exists() or len(dict(checkpoints)) != len(checkpoints):
        parser.error("Choose a new output path and a unique label for each checkpoint")
    manifest = args.dataset / "transforms.json"
    cameras = json.loads(manifest.read_text(encoding="utf-8"))["frames"]
    names = [f["file_name"] for f in cameras]
    if len(names) != 400 or len(set(names)) != 400:
        raise ValueError("Expected the original 400-camera Kitchen manifest")
    heldout = names[::8]
    args.frames = [int(name.split("-")[0]) for name in heldout]
    evaluator = importlib.import_module("_scripts.evaluate-pbr-stage1")
    result = evaluator.evaluate(args, checkpoints, visible_audit=True)
    if result["held_out_frames"] != heldout:
        raise ValueError("Material evaluation did not use the expected full held-out split")
    result["sha256"] = {"transforms": sha256(manifest), "checkpoints": {k: sha256(p) for k, p in checkpoints}}
    result["method"] = {
        "mask": "Finite material AOVs, 0 < GT depth < 1e8, max absolute GT Emit RGB <= 1e-6.",
        "quantiles": "Exact per-pixel absolute errors pooled across all valid pixels; BaseColor uses mean absolute linear RGB error per pixel.",
        "r2": "1 - sum squared residuals / sum squared GT deviations from its mean, independently per channel.",
        "out_of_range": f"Count outside [0,1] by more than {RANGE_TOL:g} in the material images.",
        "supported": "Kitchen subgroup excluding joint-zero GT labels (abs of all BaseColor and Roughness components < 1e-6); all visible pixels remain in primary scores.",
    }
    save(args.output, result)
    for label, row in result["metrics"].items():
        print(label, {k: v["mae"] for k, v in row["aggregate"].items()}, flush=True)


if __name__ == "__main__":
    main()
